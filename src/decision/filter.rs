//! Backend-agnostic relevance filter over deterministic recall.
//!
//! Shadow measures and serves bytes unchanged; enforce demotes before
//! dropping and degrades open with a labelled gap.

use super::client::{AuditRecord, DecideBackend, DecisionFault};
use crate::config::DecisionModelConfig;

/// Per-row gate outcome; order is always input-relative within a partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    /// Served in place.
    Keep,
    /// Served at the tail with a partial marker.
    Demote,
    /// Withheld from the served set.
    Drop,
    /// Beyond the judged cap; served in original relative order at the tail.
    Unjudged,
}

/// One row decision with its input index.
#[derive(Debug, Clone, PartialEq)]
pub struct RowAction {
    /// Index into the input excerpt list.
    pub index: usize,
    /// Gate outcome for the row.
    pub action: RowKind,
    /// Verdict confidence when judged.
    pub confidence: Option<f32>,
}

/// Filter outcome plus shadow tallies; never invents rows.
#[derive(Debug, Clone)]
pub struct FilterDecision {
    /// One entry per input row in the mode's serving order.
    pub actions: Vec<RowAction>,
    /// Rows offered to the gate.
    pub attempted: usize,
    /// Rows actually judged (capped).
    pub judged: usize,
    /// Kept/demoted/dropped/unjudged tallies in input terms.
    pub kept: usize,
    /// Middle verdicts, served at the tail when enforcing.
    pub demoted: usize,
    /// Confident irrelevance, withheld when enforcing.
    pub dropped: usize,
    /// Beyond-cap rows.
    pub unjudged: usize,
    /// Median judged confidence, if any verdict exists.
    pub p50_confidence: Option<f32>,
    /// Backend tag, fault-tagged when degraded.
    pub transport: String,
    /// Labelled gap note when degraded; served bytes stay deterministic.
    pub gap_note: Option<String>,
    /// Decision point judged; empty when degraded before any verdict.
    pub point: String,
    /// Spec version judged under; zero when degraded before any verdict.
    pub spec_version: u64,
    /// Fingerprint of the judging model; empty when degraded.
    pub model_fingerprint: String,
}

/// Exact id lookups never enter the gate; they resolve structurally.
#[must_use]
pub fn should_gate_query(query: &str) -> bool {
    let q = query.trim();
    !(q.is_empty() || q.starts_with("symbol_id:"))
}

/// Capped excerpt: signature, doc head, caller head, then coordinates.
#[must_use]
pub fn build_excerpt(
    signature: Option<&str>,
    doc: Option<&str>,
    callers: &[&str],
    file_line: &str,
    cap: usize,
) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if let Some(sig) = signature {
        if !sig.trim().is_empty() {
            parts.push(sig.trim());
        }
    }
    if let Some(doc) = doc {
        for line in doc.lines().take(5) {
            if !line.trim().is_empty() {
                parts.push(line.trim());
            }
        }
    }
    for caller in callers.iter().take(3) {
        if !caller.trim().is_empty() {
            parts.push(caller.trim());
        }
    }
    if !file_line.trim().is_empty() {
        parts.push(file_line.trim());
    }
    super::client::truncate_excerpt(&parts.join("\n"), cap)
}

/// Task-oriented versioned judge excerpt: identity first, signature/doc
/// head, direction-labeled caller/callee edges, and bounded source only
/// when the caller has already verified it. Shares truncation with
/// [`build_excerpt`] and returns the same single capped string shape.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_task_excerpt(
    signature: Option<&str>,
    doc: Option<&str>,
    callers: &[&str],
    callees: &[&str],
    identity: &str,
    verified_source: Option<&str>,
    cap: usize,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !identity.trim().is_empty() {
        parts.push(format!("identity: {}", identity.trim()));
    }
    if let Some(sig) = signature {
        if !sig.trim().is_empty() {
            parts.push(sig.trim().to_string());
        }
    }
    if let Some(doc) = doc {
        for line in doc.lines().take(3) {
            if !line.trim().is_empty() {
                parts.push(line.trim().to_string());
            }
        }
    }
    let clean = |values: &[&str]| -> Vec<String> {
        values
            .iter()
            .take(3)
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
            .map(str::to_string)
            .collect()
    };
    let callers = clean(callers);
    if !callers.is_empty() {
        parts.push(format!("callers: {}", callers.join(", ")));
    }
    let callees = clean(callees);
    if !callees.is_empty() {
        parts.push(format!("callees: {}", callees.join(", ")));
    }
    if let Some(source) = verified_source {
        if !source.trim().is_empty() {
            parts.push(format!("source:\n{}", source.trim()));
        }
    }
    super::client::truncate_excerpt(&parts.join("\n"), cap)
}

/// Judge capped excerpts; shadow serves input order, enforce partitions.
/// Label-aware middle: keep confident relevance, drop confident
/// irrelevance, demote everything unsure between them.
#[must_use]
pub fn classify_verdict(
    label: &str,
    confidence: f32,
    threshold_act: f32,
    threshold_review: f32,
) -> RowKind {
    if label == "relevant" && confidence >= threshold_act {
        RowKind::Keep
    } else if label == "irrelevant" && confidence >= threshold_review {
        RowKind::Drop
    } else {
        RowKind::Demote
    }
}

/// One tally line for the `decision` debug stage; the per-version
/// partition key (point, spec version, fingerprint) rides every judged
/// call so shadow tallies separate without a second channel.
#[must_use]
pub fn tally_line(
    backend_name: &str,
    audit: &AuditRecord,
    attempted: usize,
    judged: usize,
    kept: usize,
    demoted: usize,
    dropped: usize,
    unjudged: usize,
    p50_confidence: Option<f32>,
    transport: &str,
) -> String {
    format!(
        "backend={backend_name} point={} spec_version={} fingerprint={} attempted={attempted} judged={judged} kept={kept} demoted={demoted} dropped={dropped} unjudged={unjudged} p50={p50_confidence:?} transport={transport}",
        audit.point, audit.spec_version, audit.model_fingerprint,
    )
}

pub fn decision_filter(
    backend: &dyn DecideBackend,
    config: &DecisionModelConfig,
    state: &str,
    excerpts: &[String],
) -> FilterDecision {
    let attempted = excerpts.len();
    let cap = config.max_candidates.max(1);
    let judged_count = attempted.min(cap);
    let (head, tail) = excerpts.split_at(judged_count);
    let shadow = config.mode != "enforce";

    let judged_out = match backend.judge(state, head) {
        Ok(out) => out,
        Err(fault) => {
            let (kind, detail) = fault_kind(&fault);
            let transport = format!("{}:degraded:{kind}", backend.backend_name());
            tracing::debug!(
                target: "decision",
                "degraded backend={} kind={kind} detail={detail} attempted={attempted}",
                backend.backend_name(),
            );
            return FilterDecision {
                actions: (0..attempted)
                    .map(|index| RowAction {
                        index,
                        action: RowKind::Keep,
                        confidence: None,
                    })
                    .collect(),
                attempted,
                judged: 0,
                kept: attempted,
                demoted: 0,
                dropped: 0,
                unjudged: 0,
                p50_confidence: None,
                transport,
                gap_note: Some(format!(
                    "relevance gate degraded ({kind}); serving deterministic order"
                )),
                point: String::new(),
                spec_version: 0,
                model_fingerprint: String::new(),
            };
        }
    };
    let verdicts = judged_out.verdicts;
    let audit = judged_out.audit;

    let mut kinds: Vec<RowKind> = Vec::with_capacity(attempted);
    let mut confs: Vec<f32> = Vec::with_capacity(judged_count);
    for v in &verdicts {
        confs.push(v.confidence);
        kinds.push(classify_verdict(
            &v.label,
            v.confidence,
            config.threshold_act,
            config.threshold_review,
        ));
    }

    for _ in tail {
        kinds.push(RowKind::Unjudged);
    }

    let (kept, demoted, dropped, unjudged) = {
        let mut k = 0;
        let mut m = 0;
        let mut d = 0;
        let mut u = 0;
        for knd in &kinds {
            match knd {
                RowKind::Keep => k += 1,
                RowKind::Demote => m += 1,
                RowKind::Drop => d += 1,
                RowKind::Unjudged => u += 1,
            }
        }
        (k, m, d, u)
    };
    let p50_confidence = median(&confs);
    let transport = backend.backend_name().to_string();
    tracing::debug!(
        target: "decision",
        "{}",
        tally_line(
            backend.backend_name(),
            &audit,
            attempted,
            verdicts.len(),
            kept,
            demoted,
            dropped,
            unjudged,
            p50_confidence,
            &transport,
        ),
    );

    if shadow {
        // Measure only: input order, nothing withheld, drops stay tallies.
        return FilterDecision {
            actions: (0..attempted)
                .map(|index| RowAction {
                    index,
                    action: RowKind::Keep,
                    confidence: verdicts.get(index).map(|v| v.confidence),
                })
                .collect(),
            attempted,
            judged: verdicts.len(),
            kept,
            demoted,
            dropped,
            unjudged,
            p50_confidence,
            transport,
            gap_note: None,
            point: audit.point,
            spec_version: audit.spec_version,
            model_fingerprint: audit.model_fingerprint,
        };
    }
    // Enforce: kept, demoted tail, unjudged tail; drops vanish.
    let mut actions: Vec<RowAction> = Vec::with_capacity(attempted);
    for (index, kind) in kinds.iter().enumerate() {
        if *kind == RowKind::Keep {
            actions.push(RowAction {
                index,
                action: RowKind::Keep,
                confidence: verdicts.get(index).map(|v| v.confidence),
            });
        }
    }
    for (index, kind) in kinds.iter().enumerate() {
        if *kind == RowKind::Demote {
            actions.push(RowAction {
                index,
                action: RowKind::Demote,
                confidence: verdicts.get(index).map(|v| v.confidence),
            });
        }
    }
    for (index, kind) in kinds.iter().enumerate() {
        if *kind == RowKind::Unjudged {
            actions.push(RowAction {
                index,
                action: RowKind::Unjudged,
                confidence: None,
            });
        }
    }
    FilterDecision {
        actions,
        attempted,
        judged: verdicts.len(),
        kept,
        demoted,
        dropped,
        unjudged,
        p50_confidence,
        transport,
        gap_note: None,
        point: audit.point,
        spec_version: audit.spec_version,
        model_fingerprint: audit.model_fingerprint,
    }
}

fn fault_kind(fault: &DecisionFault) -> (&'static str, String) {
    match fault {
        DecisionFault::Unavailable(m) => ("unavailable", m.clone()),
        DecisionFault::Rejected(m) => ("rejected", m.clone()),
        DecisionFault::Decode(m) => ("decode", m.clone()),
    }
}

fn median(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    Some(sorted[sorted.len() / 2])
}
