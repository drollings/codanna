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
use fluent_llm::chat_transport::{ChatFault, ChatTransport, WitnessCategory};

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
/// Total character cap for the shadow analyst prompt turn.
pub const SHADOW_PROBE_TOTAL_CHARS: usize = 4_000;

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
    pub audit: Option<fluent_grounding::grounded::ModelAudit>,
    /// Named advisory diagnostics; never part of served answer gaps.
    pub gaps: Vec<Gap>,
}

const PROBE_CATEGORIES: &[WitnessCategory] = &[
    WitnessCategory::Evidence,
    WitnessCategory::Docs,
    WitnessCategory::Context,
];

fn advisory(kind: &str, detail: impl Into<String>) -> Gap {
    Gap {
        kind: kind.to_string(),
        detail: crate::decision::truncate_excerpt(&detail.into(), 240),
    }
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
    transport: &ChatTransport,
    prompt: &crate::explain::adapter::prompts::ShadowProbePrompt,
    deadline: Instant,
    abort: &fluent_concurrency::stream::StreamAbort,
) -> Result<crate::explain::adapter::analysis::StructuredAnalystResult, LaneError> {
    if abort.is_cancelled() {
        return Err(LaneError::Aborted);
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(LaneError::Deadline);
    }
    let joined = async {
        match tokio::time::timeout(
            remaining,
            crate::explain::adapter::analysis::run_structured_analyst(
                transport,
                &prompt.units,
                &prompt.budgets,
                &prompt.presentation,
                prompt.total_budget_chars,
                PROBE_CATEGORIES,
                abort.clone(),
            ),
        )
        .await
        {
            Ok(result) => Ok(result),
            Err(_) => Err(LaneError::Deadline),
        }
    };
    let result = tokio::select! {
        biased;
        () = abort.cancelled() => Err(LaneError::Aborted),
        result = joined => result,
    }?;
    if abort.is_cancelled() && result.fault.is_some() {
        return Err(LaneError::Aborted);
    }
    Ok(result)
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
    let Some(transport) = crate::explain::adapter::chat::governed_chat_transport(&settings) else {
        report.gaps.push(advisory(
            "analyst-shadow-unavailable",
            "chat transport not configured; shadow analyst probes skipped",
        ));
        return report;
    };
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
    let prompt = crate::explain::adapter::prompts::build_shadow_probe_prompt(
        query,
        context_hint,
        branches,
        evidence,
        docs,
    );
    report.dialed = true;
    let result = match run_turn(&transport, &prompt, deadline, &abort).await {
        Ok(result) => result,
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
            report.gaps.push(advisory(
                "analyst-shadow-fault",
                format!("shadow analyst transport failed: {detail}"),
            ));
            return report;
        }
    };
    if let Some(fault) = result.fault {
        use crate::explain::adapter::analysis::AnalystFault;
        match fault {
            AnalystFault::Prepare => {
                report.gaps.push(advisory(
                    "analyst-shadow-fault",
                    "shadow analyst prompt could not be prepared",
                ));
            }
            AnalystFault::Transport(fault) => {
                let kind = if matches!(fault, ChatFault::Timeout(_)) {
                    "analyst-shadow-timeout"
                } else {
                    "analyst-shadow-fault"
                };
                report.gaps.push(advisory(
                    kind,
                    format!("shadow analyst transport failed: {fault}"),
                ));
            }
        }
        return report;
    }
    let Some(report_body) = result.report else {
        report.gaps.push(advisory(
            "analyst-shadow-empty",
            "shadow analyst returned an empty reply",
        ));
        return report;
    };
    report.audit = Some(report_body.audit.clone());
    if report_body.hypothesis.is_none() {
        report.gaps.push(advisory(
            "analyst-shadow-invalid",
            "shadow analyst reply did not match the closed hypothesis schema",
        ));
        return report;
    }
    report.proposed_probes = report_body.probes.len();
    report.validated_probes = result.outcome.grounded_terms;
    if report.validated_probes.is_empty() {
        report.gaps.push(advisory(
            "analyst-shadow-ungrounded",
            format!(
                "{} proposed probe(s) did not match retained context verbatim",
                report.proposed_probes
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
