//! Deterministic fallback, digest, and model/provenance identity for
//! explain answers.
//!
//! Pure presentation-side canonicalization: deduplicate identical rows,
//! render deterministic digests and file listings, expose model identity
//! and chat availability, and hold the prompt/service budget constants.
//! Chat transport, packing, synthesis, and citation audit live in the
//! shared `fluent-llm` kernels and the adapter modules.

use crate::config::Settings;

use super::evidence::EvidenceItem;

/// Evidence block cap for one prompt; overflow is labelled, never cut silent.
pub const EXPLAIN_EVIDENCE_BUDGET_CHARS: usize = 2_500;
/// Documentation block cap for one prompt; its own budget so a doc-heavy
/// answer never crowds out the code rows.
pub const EXPLAIN_DOC_BUDGET_CHARS: usize = 1_200;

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

/// Configured model identity, independent of whether synthesis was served.
///
/// Fallback output must not erase the model name: consumers need to distinguish
/// the configured/dialed model from the optional served-synthesis audit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelIdentity {
    /// Non-empty configured model name, or `unconfigured`.
    pub model: String,
    /// Non-empty endpoint host, or `unconfigured`.
    pub host: String,
    /// Stable model fingerprint, or `unconfigured`.
    pub fingerprint: String,
    /// Whether chat stages were explicitly requested for this answer.
    pub requested: bool,
    /// Whether the configured chat transport is usable.
    pub usable: bool,
}

impl ModelIdentity {
    /// Read model identity without network I/O or changing serving state.
    #[must_use]
    pub fn from_settings(settings: &Settings, requested: bool) -> Self {
        let record = &settings.models.chat;
        let configured = record.model.trim();
        let model = if configured.is_empty() {
            "unconfigured"
        } else {
            configured
        };
        let host = if record.base_url.trim().is_empty() {
            "unconfigured".to_string()
        } else {
            let host = fluent_llm::chat_transport::endpoint_host(&record.base_url);
            if host.is_empty() {
                "unconfigured".to_string()
            } else {
                host
            }
        };
        let fingerprint = if configured.is_empty() {
            "unconfigured".to_string()
        } else {
            fluent_llm::chat_transport::model_fingerprint(configured)
        };
        Self {
            model: model.to_string(),
            host,
            fingerprint,
            requested,
            usable: chat_usable(settings),
        }
    }

    /// Serving outcome for this identity; the audit remains a separate field.
    #[must_use]
    pub fn status(&self, body_source: &str) -> &'static str {
        if body_source == "chat synthesis" {
            "served"
        } else if !self.requested {
            "disabled"
        } else if !self.usable {
            "unavailable"
        } else {
            "fallback"
        }
    }
}

/// One-line row summary: citation, head line, edges when present.
/// Shared by the digest tail, the file listing, and uncited-evidence
/// rendering so the one-line shape exists exactly once.
#[must_use]
pub fn one_line(item: &EvidenceItem) -> String {
    let citation = crate::query::citation_label(&item.file, &item.symbol);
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
    let mut keys: Vec<super::evidence::RowIdentity> = Vec::new();
    let mut out: Vec<(EvidenceItem, usize)> = Vec::new();
    for item in items {
        let key = super::evidence::row_identity_key(item);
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
/// in the JSON twin and `--trace` provenance, never in prose rows. A row
/// whose own source renders in the `Code` section drops its signature
/// here: the reader already has the real bytes, and printing the indexed
/// signature beside them is how a stale row passes for current.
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
        let citation = crate::query::citation_label(&item.file, &item.symbol);
        out.push_str(&format!("### `{citation}`\n"));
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
            if !item.signature.is_empty() && !super::render::shows_code(item) {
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

/// Presence check for the chat endpoint (constructors only, no network):
/// whether prose synthesis is available. Uses the same `[models.chat]`
/// enablement and endpoint validation as transport construction without
/// touching the decision chat client.
pub fn chat_usable(config: &Settings) -> bool {
    let record = &config.models.chat;
    if !record.enabled || record.base_url.trim().is_empty() {
        return false;
    }
    crate::config::models::check_endpoint_base_url(&record.base_url).is_ok()
}
