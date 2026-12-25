//! Shadow analyst-probe lane: one bounded governed chat turn proposes
//! probes validated verbatim against retained context and executed with
//! bounded deterministic core reads for debug/trace telemetry only.
//!
//! Shadow-only: probes never enter the served pool, order, citations,
//! gaps, budgets, or persistence. No file/cache writes and no subprocess.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::config::Settings;
use crate::documents::tree::DocBranchContext;
use crate::explain::admission::ExplainService;
use crate::explain::docs::DocSection;
use crate::explain::evidence::EvidenceItem;
use crate::explain::retrieval::CandidateBudgets;
use crate::indexing::IndexFacade;
use crate::query::{Gap, Intent};

/// Maximum probes executed per shadow analyst turn.
pub const SHADOW_PROBE_MAX_PROBES: usize = 4;
/// Bounded recall depth used by each shadow probe lookup.
pub const SHADOW_PROBE_RECALL_DEPTH: usize = 8;
/// Maximum candidate rows returned across the shadow probe lane.
pub const SHADOW_PROBE_MAX_ROWS: usize = 8;
/// Character budget for retained evidence excerpts in the probe prompt.
pub const SHADOW_PROBE_EVIDENCE_CHARS: usize = 1_200;
/// Character budget for retained documentation excerpts in the prompt.
pub const SHADOW_PROBE_DOC_CHARS: usize = 600;
/// Character cap for the displayed question in the prompt.
pub const SHADOW_PROBE_QUESTION_CHARS: usize = 500;
/// Character cap for the deterministic context hint in the prompt.
pub const SHADOW_PROBE_CONTEXT_HINT_CHARS: usize = 320;
/// Citation identities kept per executed probe for telemetry.
pub const SHADOW_PROBE_CITATION_CAP: usize = 2;

/// Metadata-only audit of the governed shadow chat turn.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ShadowProbeAudit {
    /// Model sent to the endpoint.
    pub model: String,
    /// Endpoint host.
    pub host: String,
    /// Stable model fingerprint.
    pub model_fingerprint: String,
    /// Redacted, capped chars sent.
    pub sent_chars: usize,
    /// Whether redaction ran before sending.
    pub redacted: bool,
}

/// Metadata-only result of executing one validated shadow probe.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ShadowProbeHit {
    /// Validated probe text.
    pub probe: String,
    /// Symbols resolved by the bounded core lookup.
    pub resolved_symbols: usize,
    /// Candidate rows returned by bounded retrieval.
    pub candidates: usize,
    /// Bounded citation identities seen for the probe.
    pub citations: Vec<String>,
}

/// Shadow probe lane report; advisory telemetry only.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct ShadowProbeReport {
    /// Whether the lane dialed the governed chat transport.
    pub dialed: bool,
    /// Probes proposed by the analyst reply.
    pub proposed_probes: usize,
    /// Probes accepted verbatim against retained context.
    pub validated_probes: Vec<String>,
    /// Bounded deterministic reads executed for validated probes.
    pub hits: Vec<ShadowProbeHit>,
    /// Metadata-only chat audit when a turn returned.
    pub audit: Option<ShadowProbeAudit>,
    /// Named advisory diagnostics; never part of served answer gaps.
    pub gaps: Vec<Gap>,
}

/// Bounded prompt sent to the analyst model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowProbePrompt {
    /// Existing closed-schema system instruction (evidence is data).
    pub system: String,
    /// Redacted, bounded user context.
    pub user: String,
}

fn advisory(kind: &str, detail: impl Into<String>) -> Gap {
    Gap {
        kind: kind.to_string(),
        detail: crate::decision::truncate_excerpt(&detail.into(), 240),
    }
}

/// Build the bounded shadow analyst prompt from the existing deterministic
/// context pieces. Excerpts pass through the single anonymize hook inside
/// the shared evidence/doc packers.
#[must_use]
pub fn build_shadow_probe_prompt(
    query: &str,
    context_hint: &str,
    branches: &[DocBranchContext],
    evidence: &[EvidenceItem],
    docs: &[DocSection],
) -> ShadowProbePrompt {
    let question = crate::decision::truncate_excerpt(query.trim(), SHADOW_PROBE_QUESTION_CHARS);
    let hint =
        crate::decision::truncate_excerpt(context_hint.trim(), SHADOW_PROBE_CONTEXT_HINT_CHARS);
    let branch = crate::explain::docs::branch_context_summary(branches).unwrap_or_default();
    let (evidence_text, _dropped, _ids) = crate::explain::synthesize::pack_evidence_with_budget(
        evidence,
        SHADOW_PROBE_EVIDENCE_CHARS,
    );
    let (docs_text, _cut, _doc_ids) =
        crate::explain::synthesize::pack_docs(docs, SHADOW_PROBE_DOC_CHARS);
    let mut user = format!("Question: {question}\n");
    if !hint.is_empty() {
        user.push_str(&format!("Context: {hint}\n"));
    }
    if !branch.is_empty() {
        user.push_str(&format!("Branches: {branch}\n"));
    }
    user.push_str("Evidence:\n");
    user.push_str(&evidence_text);
    if !docs_text.is_empty() {
        user.push('\n');
        user.push_str(&docs_text);
    }
    user.push_str("\nReturn the closed JSON object only.");
    let hook = fluent_decision::decision::anonymize_hook();
    ShadowProbePrompt {
        system: crate::explain::adapter::analysis::SYSTEM.to_string(),
        user: hook(&user),
    }
}

fn probe_grounded(probe: &str, retained_context: &str) -> bool {
    if !crate::explain::interpret::ground_terms(probe, retained_context).is_empty()
        || !crate::explain::interpret::ground_phrases(probe, retained_context).is_empty()
    {
        return true;
    }
    if let Some((path, symbol)) = probe.split_once(" :: ") {
        let lower = retained_context.to_lowercase();
        return [path.trim(), symbol.trim()].iter().all(|part| {
            !part.is_empty()
                && (lower.contains(&part.to_lowercase())
                    || !crate::explain::interpret::ground_terms(part, retained_context).is_empty()
                    || !crate::explain::interpret::ground_phrases(part, retained_context)
                        .is_empty())
        });
    }
    false
}

/// Keep only probes that appear verbatim in `retained_context` and pass
/// shared vocabulary grounding; order preserved and capped.
#[must_use]
pub fn validate_probes(probes: &[String], retained_context: &str) -> Vec<String> {
    let lower = retained_context.to_lowercase();
    let mut validated = Vec::new();
    for probe in probes {
        let trimmed = probe.trim();
        if trimmed.is_empty()
            || trimmed.len() > 96
            || !lower.contains(&trimmed.to_lowercase())
            || !probe_grounded(trimmed, retained_context)
        {
            continue;
        }
        if validated
            .iter()
            .any(|seen: &String| seen.eq_ignore_ascii_case(trimmed))
        {
            continue;
        }
        validated.push(trimmed.to_string());
        if validated.len() >= SHADOW_PROBE_MAX_PROBES {
            break;
        }
    }
    validated
}

fn execute_shadow_probe(
    facade: &IndexFacade,
    settings: &Settings,
    intent: Intent,
    max_rows: usize,
    probe: &str,
    calls: &AtomicUsize,
) -> ShadowProbeHit {
    calls.fetch_add(1, Ordering::SeqCst);
    let mut citations = Vec::new();
    let mut resolved = 0usize;
    if let Ok(set) =
        crate::retrieve::lookup_symbols_core(facade, &crate::retrieve::name_target(probe), None)
    {
        resolved = set.symbols.len();
        for symbol in set.symbols.iter().take(SHADOW_PROBE_CITATION_CAP) {
            let citation = crate::query::citation_label(&symbol.file_path, &symbol.name);
            if !citations.contains(&citation) {
                citations.push(citation);
            }
        }
    }
    let bundle = crate::explain::retrieval::retrieve_candidates_with_budgets(
        facade,
        settings,
        intent,
        probe,
        max_rows,
        CandidateBudgets::bounded_probe(SHADOW_PROBE_RECALL_DEPTH, max_rows),
    );
    let candidates = bundle.rows.len();
    for (item, _) in bundle.rows.iter().take(SHADOW_PROBE_CITATION_CAP) {
        if citations.len() >= SHADOW_PROBE_CITATION_CAP {
            break;
        }
        let citation = crate::query::citation_label(&item.file, &item.symbol);
        if !citations.contains(&citation) {
            citations.push(citation);
        }
    }
    ShadowProbeHit {
        probe: probe.to_string(),
        resolved_symbols: resolved,
        candidates,
        citations,
    }
}

/// Emit metadata-only shadow probe telemetry through the existing debug
/// channel; never writes files and never logs raw prompts/replies.
pub fn emit_shadow_probe_telemetry(enabled: bool, query: &str, report: &ShadowProbeReport) {
    let audit_model = report
        .audit
        .as_ref()
        .map(|audit| audit.model.clone())
        .unwrap_or_default();
    let audit_host = report
        .audit
        .as_ref()
        .map(|audit| audit.host.clone())
        .unwrap_or_default();
    let sent_chars = report
        .audit
        .as_ref()
        .map(|audit| audit.sent_chars.to_string())
        .unwrap_or_default();
    let fields = [
        ("dialed", report.dialed.to_string()),
        ("proposed_probes", report.proposed_probes.to_string()),
        (
            "validated_probes",
            report.validated_probes.len().to_string(),
        ),
        ("hits", report.hits.len().to_string()),
        (
            "resolved_symbols",
            report
                .hits
                .iter()
                .map(|hit| hit.resolved_symbols)
                .sum::<usize>()
                .to_string(),
        ),
        (
            "candidate_rows",
            report
                .hits
                .iter()
                .map(|hit| hit.candidates)
                .sum::<usize>()
                .to_string(),
        ),
        ("model", audit_model),
        ("host", audit_host),
        ("sent_chars", sent_chars),
        (
            "gaps",
            report
                .gaps
                .iter()
                .map(|gap| gap.kind.clone())
                .collect::<Vec<_>>()
                .join(","),
        ),
    ];
    crate::query::debug_emit(enabled, "analyst.probes.shadow", query, &fields);
}

enum LaneError {
    Aborted,
    Deadline,
    Fault(String),
}

async fn run_turn(
    service: &ExplainService,
    settings: Arc<Settings>,
    system: String,
    user: String,
    deadline: Instant,
    abort: &fluent_concurrency::stream::StreamAbort,
) -> Result<crate::explain::synthesize::ShadowTurn, LaneError> {
    if abort.is_cancelled() {
        return Err(LaneError::Aborted);
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(LaneError::Deadline);
    }
    let work = move || crate::explain::synthesize::shadow_analyst_turn(&settings, &system, &user);
    let joined = async {
        match tokio::time::timeout(remaining, service.run_blocking(work)).await {
            Ok(Ok(Ok(turn))) => Ok(turn),
            Ok(Ok(Err(fault))) => Err(LaneError::Fault(fault.detail().to_string())),
            Ok(Err(error)) => Err(LaneError::Fault(format!("admission fault: {error}"))),
            Err(_) => Err(LaneError::Deadline),
        }
    };
    tokio::select! {
        biased;
        () = abort.cancelled() => Err(LaneError::Aborted),
        result = joined => result,
    }
}

/// Run the bounded shadow analyst-probe lane. One governed chat turn max;
/// validated probes execute one bounded core read each and are charged to
/// `calls`. Never mutates served evidence or returns the raw reply.
#[allow(clippy::too_many_arguments)]
pub async fn run_shadow_probe_lane(
    facade: Arc<IndexFacade>,
    settings: Arc<Settings>,
    service: Arc<ExplainService>,
    query: &str,
    context_hint: &str,
    branches: &[DocBranchContext],
    evidence: &[EvidenceItem],
    docs: &[DocSection],
    intent: Intent,
    limit: usize,
    deadline: Instant,
    abort: fluent_concurrency::stream::StreamAbort,
    calls: Arc<AtomicUsize>,
) -> ShadowProbeReport {
    let report = run_shadow_probe_lane_inner(
        facade,
        Arc::clone(&settings),
        service,
        query,
        context_hint,
        branches,
        evidence,
        docs,
        intent,
        limit,
        deadline,
        abort,
        calls,
    )
    .await;
    emit_shadow_probe_telemetry(settings.recall.debug_flow, query, &report);
    report
}

#[allow(clippy::too_many_arguments)]
async fn run_shadow_probe_lane_inner(
    facade: Arc<IndexFacade>,
    settings: Arc<Settings>,
    service: Arc<ExplainService>,
    query: &str,
    context_hint: &str,
    branches: &[DocBranchContext],
    evidence: &[EvidenceItem],
    docs: &[DocSection],
    intent: Intent,
    limit: usize,
    deadline: Instant,
    abort: fluent_concurrency::stream::StreamAbort,
    calls: Arc<AtomicUsize>,
) -> ShadowProbeReport {
    let mut report = ShadowProbeReport::default();
    if !crate::explain::synthesize::shadow_analyst_configured(&settings) {
        report.gaps.push(advisory(
            "analyst-shadow-unavailable",
            "chat transport not configured; shadow analyst probes skipped",
        ));
        return report;
    }
    if abort.is_cancelled() {
        report.gaps.push(advisory(
            "analyst-shadow-aborted",
            "request cancelled before the shadow analyst turn",
        ));
        return report;
    }
    if Instant::now() >= deadline {
        report.gaps.push(advisory(
            "analyst-shadow-deadline",
            "answer deadline reached before the shadow analyst turn",
        ));
        return report;
    }
    let prompt = build_shadow_probe_prompt(query, context_hint, branches, evidence, docs);
    let retained_context = prompt.user.clone();
    report.dialed = true;
    let turn = match run_turn(
        &service,
        Arc::clone(&settings),
        prompt.system,
        prompt.user,
        deadline,
        &abort,
    )
    .await
    {
        Ok(turn) => turn,
        Err(LaneError::Aborted) => {
            report.gaps.push(advisory(
                "analyst-shadow-aborted",
                "request cancelled during the shadow analyst turn",
            ));
            return report;
        }
        Err(LaneError::Deadline) => {
            report.gaps.push(advisory(
                "analyst-shadow-timeout",
                "shadow analyst turn exceeded the answer deadline",
            ));
            return report;
        }
        Err(LaneError::Fault(detail)) => {
            let kind = if detail.contains("timed out") || detail.contains("timeout") {
                "analyst-shadow-timeout"
            } else {
                "analyst-shadow-fault"
            };
            report.gaps.push(advisory(
                kind,
                format!("shadow analyst transport failed: {detail}"),
            ));
            return report;
        }
    };
    report.audit = Some(ShadowProbeAudit {
        model: turn.audit.model,
        host: turn.audit.host,
        model_fingerprint: turn.audit.model_fingerprint,
        sent_chars: turn.audit.sent_chars,
        redacted: turn.audit.redacted,
    });
    let reply = turn.reply;
    if reply.trim().is_empty() {
        report.gaps.push(advisory(
            "analyst-shadow-empty",
            "shadow analyst returned an empty reply",
        ));
        return report;
    }
    let Some((_hypothesis, probes)) = crate::explain::adapter::analysis::parse(reply.trim()) else {
        report.gaps.push(advisory(
            "analyst-shadow-invalid",
            "shadow analyst reply did not match the closed hypothesis schema",
        ));
        return report;
    };
    report.proposed_probes = probes.len();
    report.validated_probes = validate_probes(&probes, &retained_context);
    if report.validated_probes.is_empty() {
        report.gaps.push(advisory(
            "analyst-shadow-ungrounded",
            format!(
                "{} proposed probe(s) did not match retained context verbatim",
                probes.len()
            ),
        ));
        return report;
    }
    let mut remaining_rows = limit.clamp(1, SHADOW_PROBE_MAX_ROWS);
    for probe in report.validated_probes.clone() {
        if abort.is_cancelled() {
            report.gaps.push(advisory(
                "analyst-shadow-aborted",
                "request cancelled before executing shadow probes",
            ));
            break;
        }
        if Instant::now() >= deadline {
            report.gaps.push(advisory(
                "analyst-shadow-deadline",
                "answer deadline reached during shadow probe execution",
            ));
            break;
        }
        if remaining_rows == 0 {
            report.gaps.push(advisory(
                "analyst-shadow-budget",
                "shadow probe row budget exhausted",
            ));
            break;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            report.gaps.push(advisory(
                "analyst-shadow-deadline",
                "answer deadline reached during shadow probe execution",
            ));
            break;
        }
        let probe_facade = Arc::clone(&facade);
        let probe_settings = Arc::clone(&settings);
        let probe_calls = Arc::clone(&calls);
        let probe_text = probe.clone();
        let max_rows = remaining_rows;
        let work = move || {
            execute_shadow_probe(
                &probe_facade,
                &probe_settings,
                intent,
                max_rows,
                &probe_text,
                &probe_calls,
            )
        };
        let joined = async {
            match tokio::time::timeout(remaining, service.run_blocking(work)).await {
                Ok(Ok(hit)) => Ok(hit),
                Ok(Err(error)) => Err(LaneError::Fault(format!("probe admission fault: {error}"))),
                Err(_) => Err(LaneError::Deadline),
            }
        };
        let outcome = tokio::select! {
            biased;
            () = abort.cancelled() => Err(LaneError::Aborted),
            result = joined => result,
        };
        match outcome {
            Ok(hit) => {
                remaining_rows = remaining_rows.saturating_sub(hit.candidates.min(max_rows));
                report.hits.push(hit);
            }
            Err(LaneError::Aborted) => {
                report.gaps.push(advisory(
                    "analyst-shadow-aborted",
                    "request cancelled during shadow probe execution",
                ));
                break;
            }
            Err(LaneError::Deadline) => {
                report.gaps.push(advisory(
                    "analyst-shadow-timeout",
                    "shadow probe exceeded the answer deadline",
                ));
                break;
            }
            Err(LaneError::Fault(detail)) => {
                report.gaps.push(advisory(
                    "analyst-shadow-fault",
                    format!("shadow probe failed: {detail}"),
                ));
                break;
            }
        }
    }
    report
}
