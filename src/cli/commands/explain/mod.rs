//! Explain command: locally orchestrated codebase answers, read-only.
//!
//! Pipeline: classify intent → resolve or recall evidence → advisory
//! judge (shadow only) → model prose when configured and cited, else
//! deterministic digest. Nothing here edits, persists, or reindexes.

pub mod docs;
pub mod evidence;
pub mod interpret;
pub mod plan;
mod project;
pub mod rank;
pub mod render;
pub mod snippet;
pub mod synthesize;

pub use plan::{ExplainPlan, intent_label, plan, planned_searches, render_json, render_text};

use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::io::ExitCode;
use crate::query::{
    GAP_TRUNCATED, Gap, GroundedHit, Intent, apply_budget, classify, debug_emit, row_names_subject,
};

use evidence::{EXPLAIN_DEFAULT_LIMIT, EXPLAIN_MAX_ITEMS, Evidence, collect};
use render::{
    Answer, DoctrineProvenance, Provenance, Substantiation, render_answer_json, render_markdown,
};
use synthesize::{
    EXPLAIN_DOC_BUDGET_CHARS, EXPLAIN_EVIDENCE_BUDGET_CHARS, EXPLAIN_QUESTION_CHARS, ModelAudit,
    Synthesis, USER_MESSAGE_CAP, deterministic_digest, file_digest, pack_docs, pack_evidence,
    synthesize, user_message,
};

/// Arguments for the explain command.
pub struct ExplainArgs {
    /// Question words, joined with spaces.
    pub query: Vec<String>,
    /// Machine-readable output.
    pub json: bool,
    /// Plan only: classify and report searches, skip evidence.
    pub plan_only: bool,
    /// Maximum evidence items served.
    pub limit: Option<usize>,
    /// Skip the model even when configured; serve the digest.
    pub no_chat: bool,
    /// Include routing and judge provenance.
    pub trace: bool,
}

/// Fail-closed embeddings gate shared by the CLI and the MCP tool.
/// `explain` answers from fused lexical+vector recall; a missing or
/// incompatible embedding backend would silently reduce it to a
/// lexical-only pool, so both surfaces refuse instead. Plan-only is
/// exempt at the call site: it never collects evidence.
///
/// Three outcomes: vectors present answer immediately; vectors absent while an
/// index operation holds the activity lock wait (bounded) then re-check;
/// vectors absent with nothing running refuse immediately. The wait never
/// holds the facade guard: the MCP handler drops its read guard before
/// waiting and re-acquires after (holding it would deadlock against the
/// writer it waits for).
pub fn vectors_gate(indexer: &IndexFacade) -> Result<(), String> {
    let deadline =
        std::time::Duration::from_millis(indexer.settings().indexing.index_activity_wait_ms);
    vectors_gate_with_deadline(indexer, deadline)
}

/// Bound for the pause gate: how long `explain` waits for an in-progress
/// index operation before refusing with the distinct still-running message.
/// A resource-liveness bound, not a correctness threshold: it caps caller
/// latency while an indexer that will produce vectors runs. Calibrated
/// against measured index-operation latencies with headroom.
pub const INDEX_ACTIVITY_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Gate outcome before any waiting: what the current state says.
pub enum GateDecision {
    /// Vectors present: answer immediately.
    Ready,
    /// No vectors but an index operation is running: wait, then re-check.
    Wait,
    /// No vectors and nothing running: refuse immediately (no penalty).
    NoVectors { count: usize },
    /// Incompatible stamp: its own fault, its own message, never the wait path.
    Incompatible,
    /// The liveness sensor faulted: distinct from running, never waited on.
    Io { error: String },
}

/// Classify the current state without waiting.
pub fn gate_decision(indexer: &IndexFacade) -> GateDecision {
    if indexer.is_semantic_incompatible() {
        return GateDecision::Incompatible;
    }
    if indexer.has_usable_vectors() {
        return GateDecision::Ready;
    }
    match probe_activity(indexer.settings()) {
        crate::io::file_lock::ProbeOutcome::Held => GateDecision::Wait,
        crate::io::file_lock::ProbeOutcome::Free => GateDecision::NoVectors {
            count: indexer.semantic_search_embedding_count(),
        },
        crate::io::file_lock::ProbeOutcome::Io { error } => GateDecision::Io { error },
    }
}

/// Marker path for an index directory's activity lock.
pub fn activity_lock_path(settings: &Settings) -> std::path::PathBuf {
    crate::io::file_lock::IndexActivity::lock_path(&settings.index_path)
}

/// Tri-state liveness probe used by the synchronous/CLI and spawn-blocked
/// paths: absent marker is free without creating anything; a live holder
/// is held; any sensor fault is `Io` and never `Held`.
pub fn probe_activity(settings: &Settings) -> crate::io::file_lock::ProbeOutcome {
    let path = activity_lock_path(settings);
    crate::io::file_lock::probe_shared(&path)
}

/// True when an index operation currently holds the activity lock.
/// Sensor faults are not liveness: they report false here so the gate can
/// name the `Io` cause instead of misdiagnosing a fault as running.
pub fn activity_present(settings: &Settings) -> bool {
    matches!(
        probe_activity(settings),
        crate::io::file_lock::ProbeOutcome::Held
    )
}

/// Wait for any in-progress index operation to release the activity lock.
/// Returns true when no operation is running (or one finished in time).
/// A sensor fault refuses immediately without sleeping, and the wait never
/// creates the marker or its parent on a read-only path.
pub fn wait_for_activity(settings: &Settings, deadline: std::time::Duration) -> bool {
    let path = activity_lock_path(settings);
    matches!(
        crate::io::file_lock::FileLock::wait_shared(&path, deadline),
        crate::io::file_lock::SharedWaitOutcome::Free
    )
}

fn no_vectors_message(count: usize) -> String {
    format!(
        "explain requires working embeddings, but the semantic index holds {count} vectors.\nEnable semantic search ([semantic_search].enabled = true with a configured embedding backend), then run 'codanna index' to build vectors."
    )
}

fn io_message(error: &str) -> String {
    format!(
        "explain cannot check whether an index operation is running: {error}.\nInspect the index directory permissions and retry; no degraded answer was served."
    )
}

fn still_running_message(deadline: std::time::Duration) -> String {
    format!(
        "explain paused for an in-progress index operation (waited {}s) that is still running.\nWait for indexing to finish and retry, or investigate a stuck indexer; no degraded answer was served.",
        deadline.as_secs()
    )
}

/// Refusal text for a settled gate outcome: the single map behind the
/// CLI wait path, the MCP recheck, and the in-answer precondition so
/// every surface names the same cause. `Ready` and `Wait` have no
/// settled refusal here (`Wait` means the caller still owes a wait).
#[must_use]
pub fn refusal_for_gate(_indexer: &IndexFacade, decision: GateDecision) -> Option<String> {
    match decision {
        GateDecision::Ready | GateDecision::Wait => None,
        GateDecision::Incompatible => Some("explain requires working embeddings, but the persisted semantic index is incompatible with the configured embedding backend.\nRe-index embeddings with: codanna index <path> --force".to_string()),
        GateDecision::NoVectors { count } => Some(no_vectors_message(count)),
        GateDecision::Io { error } => Some(io_message(&error)),
    }
}

/// CLI/direct gate: blocks up to `deadline` when an index operation is
/// running, without holding any facade guard (the caller owns that discipline).
pub fn vectors_gate_with_deadline(
    indexer: &IndexFacade,
    deadline: std::time::Duration,
) -> Result<(), String> {
    if indexer.is_semantic_incompatible() {
        return Err("explain requires working embeddings, but the persisted semantic index is incompatible with the configured embedding backend.\nRe-index embeddings with: codanna index <path> --force".to_string());
    }
    if indexer.has_usable_vectors() {
        return Ok(());
    }
    match probe_activity(indexer.settings()) {
        crate::io::file_lock::ProbeOutcome::Free => {
            let count = indexer.semantic_search_embedding_count();
            return Err(no_vectors_message(count));
        }
        crate::io::file_lock::ProbeOutcome::Io { error } => {
            return Err(io_message(&error));
        }
        crate::io::file_lock::ProbeOutcome::Held => {}
    }
    if wait_for_activity(indexer.settings(), deadline) {
        if indexer.has_usable_vectors() {
            return Ok(());
        }
        // Re-probe: a fault that arrived during the wait is still a fault,
        // never a still-running refusal.
        if let crate::io::file_lock::ProbeOutcome::Io { error } = probe_activity(indexer.settings())
        {
            return Err(io_message(&error));
        }
        let count = indexer.semantic_search_embedding_count();
        return Err(no_vectors_message(count));
    }
    // A fault that arrived during the wait refuses as a fault.
    if let crate::io::file_lock::ProbeOutcome::Io { error } = probe_activity(indexer.settings()) {
        return Err(io_message(&error));
    }
    Err(still_running_message(deadline))
}

/// Rendered outputs of one explain run: the requested body plus a separate
/// notes channel (capability notes: stderr on the CLI, a second content
/// block over MCP). The JSON twin is never concatenated with prose.
pub enum ExplainBody {
    Markdown(String),
    Json(String),
}

pub struct ExplainOutput {
    pub body: ExplainBody,
    pub notes: Vec<String>,
}

/// Run the explain command: plan, collect, synthesize, render.
pub fn run(args: ExplainArgs, indexer: &IndexFacade) -> ExitCode {
    run_with_vector_check(args, indexer, true)
}

/// Deterministic fixture runner: same rendering without the vector
/// precondition. Tests covering recall, synthesis, and rendering opt in
/// explicitly; serving paths always use `run`.
#[doc(hidden)]
pub fn run_without_vector_precondition(args: ExplainArgs, indexer: &IndexFacade) -> ExitCode {
    run_with_vector_check(args, indexer, false)
}

fn run_with_vector_check(
    args: ExplainArgs,
    indexer: &IndexFacade,
    enforce_vectors: bool,
) -> ExitCode {
    let outcome = if enforce_vectors {
        answer(&args, indexer)
    } else {
        answer_without_vector_precondition(&args, indexer)
    };
    match outcome {
        Err(detail) => {
            eprintln!("Error: {detail}");
            ExitCode::GeneralError
        }
        Ok(out) => {
            // Notes first: the historical run printed capability notes to
            // stderr before rendering the answer, so combined captures
            // (2>&1) keep their order.
            for note in &out.notes {
                eprintln!("{note}");
            }
            match out.body {
                ExplainBody::Json(body) => println!("{body}"),
                ExplainBody::Markdown(body) => {
                    if args.plan_only {
                        // Plan text keeps its historical trailing newline.
                        println!("{body}");
                    } else {
                        print!("{body}");
                    }
                }
            }
            ExitCode::Success
        }
    }
}

/// Answer a question without printing: the shared pipeline behind the CLI
/// and the MCP `explain` tool. `Err` carries the one-line diagnostic the
/// CLI prints as `Error: {detail}` and MCP returns as a tool error.
pub fn answer(args: &ExplainArgs, indexer: &IndexFacade) -> Result<ExplainOutput, String> {
    answer_with_vector_check(args, indexer, true)
}

/// Deterministic fixture seam: the same pipeline without the vector
/// precondition. Integration tests covering recall, synthesis, and
/// rendering opt in explicitly here so a strict production gate cannot
/// be bypassed silently from serving paths, which always use `answer`.
#[doc(hidden)]
pub fn answer_without_vector_precondition(
    args: &ExplainArgs,
    indexer: &IndexFacade,
) -> Result<ExplainOutput, String> {
    answer_with_vector_check(args, indexer, false)
}

fn answer_with_vector_check(
    args: &ExplainArgs,
    indexer: &IndexFacade,
    enforce_vectors: bool,
) -> Result<ExplainOutput, String> {
    if args.plan_only {
        return match plan(&args.query) {
            Err(detail) => Err(detail),
            Ok(current) => {
                let body = if args.json {
                    ExplainBody::Json(render_json(&current).to_string())
                } else {
                    ExplainBody::Markdown(render_text(&current))
                };
                Ok(ExplainOutput {
                    body,
                    notes: Vec::new(),
                })
            }
        };
    }
    let prepared = prepare_collected(args, indexer, enforce_vectors)?;
    finish_prepared(args, prepared)
}

/// Owned code evidence plus the settings snapshot behind it, ready for any
/// additional document lookup before the final composition. The snapshot
/// freezes budgets and model authorization at collection time; later stages
/// never re-read live settings or re-collect code rows.
struct PreparedAnswer {
    query: String,
    intent: Intent,
    confidence: f32,
    subject: Vec<String>,
    limit: usize,
    no_chat: bool,
    plan_only: bool,
    evidence: Evidence,
    settings: Settings,
}

fn prepare_collected(
    args: &ExplainArgs,
    indexer: &IndexFacade,
    enforce_vectors: bool,
) -> Result<PreparedAnswer, String> {
    let query = args.query.join(" ");
    if query.trim().is_empty() {
        return Err("explain requires a question".to_string());
    }
    // Shared precondition: a genuine vector fault refuses even if lexical
    // retrieval would succeed, so bypassing the outer wait adapter cannot
    // silently serve a lexical-only full answer. No waiting here; the
    // caller owns the wait discipline and the guard release around it.
    // Deterministic fixtures opt out explicitly through the seam above.
    if enforce_vectors {
        match gate_decision(indexer) {
            GateDecision::Ready => {}
            GateDecision::Wait => return Err(still_running_message(INDEX_ACTIVITY_WAIT)),
            other => {
                if let Some(detail) = refusal_for_gate(indexer, other) {
                    return Err(detail);
                }
            }
        }
    }
    let config: &Settings = indexer.settings();
    let verdict = classify(&query);
    let limit = args
        .limit
        .unwrap_or(EXPLAIN_DEFAULT_LIMIT)
        .clamp(1, EXPLAIN_MAX_ITEMS);
    let evidence = collect(
        indexer,
        config,
        verdict.intent,
        &query,
        limit,
        !args.no_chat,
    );
    Ok(PreparedAnswer {
        query,
        intent: verdict.intent,
        confidence: verdict.confidence,
        subject: verdict.subject,
        limit,
        no_chat: args.no_chat,
        plan_only: args.plan_only,
        evidence,
        settings: config.clone(),
    })
}

fn finish_prepared(args: &ExplainArgs, prepared: PreparedAnswer) -> Result<ExplainOutput, String> {
    let PreparedAnswer {
        query,
        intent,
        confidence,
        subject,
        limit,
        no_chat,
        plan_only,
        mut evidence,
        settings,
    } = prepared;
    let _ = limit;
    let config: &Settings = &settings;
    let route = route_of(intent, &evidence);
    // Advisory rerank over the served set: positions only, keep-all by
    // construction. A verified permutation reorders serving rows; an
    // invalid or missing one keeps deterministic order. Nothing is ever
    // dropped: ordering is the only thing the model may change.
    let mut reranked = false;
    // Model legs are advisory: a leg that fails to respond costs its
    // contribution (judged order, chat permutation, prose) and is named,
    // never the answer. (`--no-chat` skips the chat legs outright;
    // plan-only returns before any dial, and empty evidence abstains
    // without dialing.)
    let model_expected = !no_chat && !plan_only;
    let mut model_faults: Vec<String> = Vec::new();
    // Chat rerank over the served set: positions only, keep-all by
    // construction. A verified permutation is applied to items/citations
    // in lockstep and reported; an invalid or missing one keeps
    // deterministic order. Intent scopes relevance; judge labels steer,
    // never bind.
    if !no_chat
        && (evidence.recall_rung.is_some() || evidence.list_only)
        && evidence.items.len() > 1
    {
        // Advisory rerank over the served set: positions only, keep-all
        // by construction, deterministic fallback on any invalid reply.
        // Intent scopes relevance; judge labels steer, never bind.
        let (order, gap) =
            synthesize::rerank(config, &query, intent_label(intent), &evidence.items);
        if let Some(gap) = gap {
            if model_expected {
                model_faults.push(format!("chat rerank failed to respond ({})", gap.detail));
            }
            evidence.gaps.push(gap);
        }
        if let Some(permutation) = order {
            // Verified-permutes: the proposal must be a permutation of
            // the served positions, else it is ignored (the gap from
            // `rerank` already names the miss). A well-formed proposal
            // reorders serving rows; nothing is dropped.
            let valid = permutation.len() == evidence.items.len() && {
                let mut sorted = permutation.clone();
                sorted.sort_unstable();
                sorted.into_iter().enumerate().all(|(i, v)| i == v)
            };
            if valid {
                evidence::apply_permutation(
                    &mut evidence.items,
                    &mut evidence.citations,
                    &permutation,
                );
                reranked = true;
                debug_emit(
                    config.recall.debug_flow,
                    "chat.rerank.applied",
                    &query,
                    &[
                        ("proposed", format!("{permutation:?}")),
                        ("served", "reranked".to_string()),
                    ],
                );
            }
        }
        debug_emit(
            config.recall.debug_flow,
            "evidence.final_order",
            &query,
            &[
                (
                    "served",
                    evidence
                        .items
                        .iter()
                        .take(8)
                        .map(|item| format!("{} :: {}#{}", item.file, item.symbol, item.symbol_id))
                        .collect::<Vec<_>>()
                        .join(","),
                ),
                ("count", evidence.items.len().to_string()),
                ("reranked", reranked.to_string()),
            ],
        );
    }
    let (body, model, extra_gap) =
        compose(config, &query, intent_label(intent), &mut evidence, no_chat);
    if let Some(gap) = extra_gap {
        // An unconfigured chat leg is already named before collection;
        // repeating it here would print the same sentence twice.
        if model_expected && gap.kind != "synthesis-withheld" && gap.kind != "chat-unconfigured" {
            model_faults.push(format!("chat synthesis failed to respond ({})", gap.detail));
        }
        evidence.gaps.push(gap);
    }
    if evidence.doctrine_abstained && !evidence.doctrine_reasons.is_empty() {
        evidence.gaps.push(Gap {
            kind: "abstain".to_string(),
            detail: evidence.doctrine_reasons.join("; "),
        });
    }
    // Degraded judging on a digest-served answer (the `--no-chat` path)
    // is named, never silent: order is deterministic, not judged.
    if evidence.degraded && !evidence.items.is_empty() {
        evidence.gaps.push(Gap {
            kind: "judge-degraded".to_string(),
            detail: "relevance judging unavailable; serving deterministic order".to_string(),
        });
    }
    // The capability probe lives here so both transports narrate it: a
    // missing or unusable chat/decision endpoint produces a note in
    // `ExplainOutput::notes` on the CLI and over MCP alike. Same
    // constructors as the dispatch probe, no network.
    // A leg that failed to respond is reported, not fatal: the
    // deterministic path answers without it, and refusing would trade a
    // usable cited answer for nothing. Judge degradation (faults, open
    // breaker, short replies, unavailable ladder) and declined remote
    // choices are recorded on the evidence; rerank/synthesis faults
    // arrive as gaps above. Rescue-pass dials stay best-effort.
    let mut notes = Vec::new();
    if model_expected {
        let chat_usable = synthesize::chat_usable(config);
        let decision = &config.models.decision;
        let decision_usable = decision.enabled
            && decision.validate().is_ok()
            && crate::decision::backend_for(crate::decision::ModelRole::Decision, config).is_some();
        if !chat_usable {
            model_faults.push(
                "chat: no usable [models.chat] endpoint; the digest serves instead of prose."
                    .to_string(),
            );
        }
        if !decision_usable {
            model_faults.push(
                "decision: no usable [models.decision] backend; rows serve in deterministic order."
                    .to_string(),
            );
        }
        if evidence.degraded {
            model_faults.push("decision judging degraded (no usable verdicts)".to_string());
        }
        if evidence.choice_fault {
            model_faults.push("decision choice declined to choose".to_string());
        }
    }
    if !model_faults.is_empty() {
        let chat = &config.models.chat;
        let decision = &config.models.decision;
        notes.push("Note: explain answered without full model capability:".to_string());
        for fault in &model_faults {
            notes.push(format!("  - {fault}"));
        }
        notes.push(format!(
            "Endpoints: chat {} model '{}' | decision {} model '{}'. Order and body follow the deterministic path.",
            chat.base_url, chat.model, decision.base_url, decision.model
        ));
    }
    let (body, budget_gap) = apply_budget(&body, intent);
    if let Some(gap) = budget_gap {
        evidence.gaps.push(gap);
    }
    let planned = planned_searches(intent)
        .into_iter()
        .map(str::to_string)
        .collect();
    // Body source is derivable here exactly once: card wins, then a
    // served model audit, then abstention, else the offline digest.
    let body_source = if evidence.card_text.is_some() {
        "project card"
    } else if model.is_some() {
        "chat synthesis"
    } else if evidence.items.is_empty() {
        "abstain"
    } else {
        "deterministic digest"
    }
    .to_string();
    let answer = Answer {
        query: query.clone(),
        intent: intent_label(intent).to_string(),
        confidence,
        subject,
        terms: evidence::order_terms_original(&query),
        domain: evidence.domain.clone(),
        scope: evidence.scope.clone(),
        planned_searches: planned,
        body,
        evidence: evidence.items.clone(),
        docs: evidence.docs.clone(),
        gaps: evidence.gaps.clone(),
        provenance: Provenance {
            route,
            body_source,
            auth: evidence.auth.clone(),
            judged: evidence.judged,
            rungs: evidence.rungs.clone(),
            degraded: evidence.degraded,
            model,
            reranked,
            followup: evidence.followup_terms.clone(),
            interpreted: evidence.interpreted_fresh,
            doctrine: DoctrineProvenance {
                abstained: evidence.doctrine_abstained,
                reasons: evidence.doctrine_reasons.clone(),
            },
            row_labels: row_label_counts(&evidence),
            substantiation: substantiation_of(&evidence),
        },
    };
    Ok(ExplainOutput {
        body: if args.json {
            ExplainBody::Json(render_answer_json(&answer).to_string())
        } else {
            ExplainBody::Markdown(render_markdown(&answer, args.trace))
        },
        notes,
    })
}

/// Why prose was or was not written over the served pool. The single
/// place that decides: documentation substantiates on its own, an
/// unjudged pool falls back to top-row content, otherwise the grounding
/// gate's own doubt vetoes even a partial row. The judge's labels rank
/// rows; they never override the gate's abstention.
#[must_use]
pub fn substantiation_of(evidence: &Evidence) -> Substantiation {
    if docs::substantiates(&evidence.docs) {
        return Substantiation::DocsOnly;
    }
    let judged_ran = evidence.items.iter().any(|item| {
        matches!(
            item.judge.as_ref().map(|mark| mark.label.as_str()),
            Some("relevant" | "partial" | "irrelevant")
        )
    });
    if !judged_ran {
        if evidence.items.is_empty() {
            let mut reasons = evidence.doctrine_reasons.clone();
            if reasons.is_empty() {
                reasons.push("no evidence".to_string());
            }
            return Substantiation::Ungrounded { reasons };
        }
        let contentful = evidence
            .items
            .first()
            .is_some_and(|top| !top.signature.is_empty() || !top.doc.is_empty());
        if contentful {
            return Substantiation::Grounded;
        }
        return Substantiation::Ungrounded {
            reasons: vec!["no judged rows and the top row carries no content".to_string()],
        };
    }
    if evidence.doctrine_abstained {
        let mut reasons = evidence.doctrine_reasons.clone();
        if reasons.is_empty() {
            reasons.push("grounding abstained".to_string());
        }
        return Substantiation::Ungrounded { reasons };
    }
    for item in &evidence.items {
        if matches!(
            item.judge.as_ref().map(|mark| mark.label.as_str()),
            Some("relevant" | "partial")
        ) {
            return Substantiation::Grounded;
        }
    }
    Substantiation::Ungrounded {
        reasons: vec!["no served row was judged relevant".to_string()],
    }
}

/// Count of served rows per judge label. Unmarked rows count as
/// `unjudged`; unexpected labels pass through under their own name so a
/// future label never collapses into another bucket silently.
#[must_use]
pub fn row_label_counts(evidence: &Evidence) -> std::collections::BTreeMap<String, usize> {
    let mut counts = std::collections::BTreeMap::new();
    for item in &evidence.items {
        let label = item
            .judge
            .as_ref()
            .map(|mark| mark.label.as_str())
            .unwrap_or("unjudged");
        *counts.entry(label.to_string()).or_insert(0) += 1;
    }
    counts
}

/// Routing label for provenance: how evidence was reached.
fn route_of(intent: Intent, evidence: &Evidence) -> String {
    if evidence.scope == "file" {
        return "file scope".to_string();
    }
    if intent == Intent::Orientation || evidence.card_text.is_some() {
        return "card".to_string();
    }
    if evidence.items.is_empty() {
        return "abstain".to_string();
    }
    if evidence.list_only {
        return "ambiguity-list".to_string();
    }
    if let Some(rung) = &evidence.recall_rung {
        return format!("ladder recall ({rung})");
    }
    if evidence.scope == "single-symbol" {
        return "steer single-symbol".to_string();
    }
    "steer multi-symbol".to_string()
}

/// Compose the body: empty evidence abstains without dialing, lists and
/// `--no-chat` serve the digest, otherwise the model earns its turn.
/// Intent scopes prose relevance; the citation bar still binds claims.
pub fn compose(
    config: &Settings,
    query: &str,
    intent: &str,
    evidence: &mut Evidence,
    no_chat: bool,
) -> (String, Option<ModelAudit>, Option<Gap>) {
    // Earned doc-only answer: zero code rows but a verified, task-qualified
    // section serves a citable excerpt. Generic, unqualified, or empty doc
    // pools still abstain below. Single selection point; unverified docs
    // never activate prose.
    let terms = evidence::order_terms(query);
    let doc_terms = docs::required_terms(query);
    let qualified_doc: Option<docs::DocSection> = if evidence.card_text.is_none() {
        docs::select_answer(&evidence.docs, &doc_terms).cloned()
    } else {
        None
    };
    if evidence.items.is_empty() && evidence.card_text.is_none() {
        match qualified_doc.as_ref() {
            Some(doc) => {
                let excerpt = docs::digest_excerpt(doc);
                if no_chat {
                    return (excerpt, None, None);
                }
                // Chat-allowed path keeps only task-qualified sections for
                // synthesis; unqualified sections never reach prose.
                let qualified: Vec<_> = evidence
                    .docs
                    .iter()
                    .filter(|section| docs::qualifies(section, &doc_terms))
                    .cloned()
                    .collect();
                if qualified.is_empty() {
                    return ("No evidence met this question.".to_string(), None, None);
                }
                evidence.docs = qualified;
                // Fall through to the shared doc-carrying composition below.
            }
            None => {
                return ("No evidence met this question.".to_string(), None, None);
            }
        }
    }
    // A task-qualified doc section (heading names the question and the
    // section grounds every required query atom) decides the answer over a
    // code pool that merely shares a word. Exact lookups, listings, file
    // scopes, caller lists, and cards keep their own paths.
    let doc_leads = qualified_doc.is_some()
        && !evidence.list_only
        && evidence.scope != "file"
        && evidence.scope != "single-symbol"
        && intent != intent_label(Intent::CallerSeeking)
        && intent != intent_label(Intent::Exact);
    // Two views of the same rows. The model sees only rows that earn it:
    // a row the judge read and dismissed anchors nothing, and prose over it
    // attaches claims to evidence that answers none of them. The digest
    // keeps the primary row as its anchor — a deterministic listing cannot
    // mis-cite, and the inline caveat already names the dismissed pool.
    // The rest still serve (JSON, and a counted line in Markdown).
    //
    // Listings are exempt from the relevance gate: an ambiguity list is
    // the answer, and a caller list answers "who calls" by being the
    // callers. Filtering those by term overlap drops exactly the rows the
    // question asked for.
    let structural = evidence.list_only || intent == intent_label(Intent::CallerSeeking);
    let mut prompt_rows: Vec<evidence::EvidenceItem> = evidence
        .items
        .iter()
        .filter(|item| {
            structural || (evidence::worth_serving(item, &terms) && !evidence::is_dismissed(item))
        })
        .cloned()
        .collect();
    let digest_rows: Vec<evidence::EvidenceItem> = evidence
        .items
        .iter()
        .enumerate()
        .filter(|(index, item)| structural || *index == 0 || evidence::worth_serving(item, &terms))
        .map(|(_, item)| item.clone())
        .collect();
    // A caller the `Code` section already shows as a call site (file, line,
    // and the calling text) teaches nothing again as a bare one-liner; the
    // rows that survive are the callers no call site covered.
    let digest_rows: Vec<evidence::EvidenceItem> = if intent == intent_label(Intent::CallerSeeking)
    {
        let shown: Vec<(&str, &str)> = evidence
            .items
            .first()
            .map(|primary| {
                primary
                    .usage
                    .iter()
                    .map(|site| (site.file.as_str(), site.symbol.as_str()))
                    .collect()
            })
            .unwrap_or_default();
        digest_rows
            .into_iter()
            .enumerate()
            .filter(|(index, item)| {
                *index == 0
                    || !shown
                        .iter()
                        .any(|(file, symbol)| *file == item.file && *symbol == item.symbol)
            })
            .map(|(_, item)| item)
            .collect()
    } else {
        digest_rows
    };
    if doc_leads {
        evidence
            .docs
            .retain(|section| docs::qualifies(section, &doc_terms));
        prompt_rows.clear();
    }
    let hidden = if doc_leads {
        0
    } else {
        evidence.items.len().saturating_sub(prompt_rows.len())
    };
    if hidden > 0 {
        evidence.gaps.push(Gap {
            kind: GAP_TRUNCATED.to_string(),
            detail: format!(
                "{hidden} candidate row(s) share no term with the question; not shown to the model"
            ),
        });
    }
    // Whether a doc section decides the question on its own: a top
    // section that is maximally on-topic (heading hit plus every query
    // term), or documentation standing alone beside a code pool that
    // shares no term at all. Beside such sections the code pool is
    // commentary; without one, served docs are context, not an answer.
    let docs_carry = evidence
        .docs
        .first()
        .is_some_and(|doc| docs::qualifies(doc, &doc_terms))
        || (!evidence.docs.is_empty()
            && !evidence
                .items
                .iter()
                .any(|item| evidence::coverage_of(item, &terms) > 0));
    // Nothing confirmed anywhere: the gate abstained or the judge
    // dismissed every served row.
    let unanswered = evidence.doctrine_abstained
        || evidence
            .gaps
            .iter()
            .any(|gap| gap.kind == "no-relevant-hit");
    let fallback = match &evidence.card_text {
        Some(card) => card.clone(),
        None if evidence.scope == "file" => file_digest(&evidence.items),
        // A task-qualified documentation section decides the question;
        // deterministic path serves its citable excerpt, and chat failures
        // fall back to the same excerpt. Candidate code rows stay in JSON.
        None if doc_leads => qualified_doc
            .as_ref()
            .map(docs::digest_excerpt)
            .unwrap_or_default(),
        // Documentation answers and an ungrounded code pool: leading the
        // body with a code row that shares no term would read as the
        // answer. The `Docs` section carries it; the rows stay in JSON.
        // A top section that is maximally on-topic decides; otherwise
        // the miss is named below, even with docs present.
        None if docs_carry => {
            "No code row grounds the question; the documentation sections below answer this."
                .to_string()
        }
        // Refusal in the body, not just the margins: when nothing served
        // is confirmed and no doc section decides the question, the digest
        // says so up front in plain abstention vocabulary. The rows (and
        // any served sections) still render below for audit; only the
        // narrative is withheld. A JSON consumer reading `answer` sees
        // the doubt, not just the Markdown margins.
        None if unanswered => {
            format!(
                "No code row was judged relevant; treat the rows below as best-effort candidates.\n\n{}",
                deterministic_digest(&digest_rows)
            )
        }
        None => deterministic_digest(&digest_rows),
    };
    // Listings, file indexes, and caller questions are indexes, not
    // narratives: the deterministic listing serves directly, no model turn
    // earns them. "Who calls X" is answered by the call sites themselves,
    // and prose over a flat edge list is where a model swaps directions.
    if evidence.list_only
        || evidence.scope == "file"
        || no_chat
        || intent == intent_label(Intent::CallerSeeking)
    {
        return (fallback, None, None);
    }
    // Prose over a pool that answers nothing is how a model invents an
    // answer: it will connect whatever rows it was shown. When the
    // grounding gate abstained or the judge found nothing relevant, the
    // digest serves and names the miss. Rows still serve; only the
    // narrative is withheld. Unjudged pools (no decision backend) carry
    // no producer doubt, so they still earn prose.
    if evidence.card_text.is_none() {
        match substantiation_of(evidence) {
            Substantiation::Grounded | Substantiation::DocsOnly => {}
            Substantiation::Ungrounded { reasons } => {
                let detail = if reasons.is_empty() {
                    "no served row was judged relevant; prose withheld, digest served".to_string()
                } else {
                    format!("{}; prose withheld, digest served", reasons.join("; "))
                };
                return (
                    fallback,
                    None,
                    Some(Gap {
                        kind: "synthesis-withheld".to_string(),
                        detail,
                    }),
                );
            }
        }
    }
    // Joint whole-record budgeting under one cap: the question display
    // is capped first (labelled), then evidence keeps whole redacted
    // records in order, then docs keep whole sections in the remainder.
    // Nothing char-cuts a citation record; over-budget tails are omitted
    // whole with known counts. Budgets bind model-visible bytes
    // (redacted before the cut); retained IDs are the sent set prose
    // must cite.
    let question_capped = crate::decision::truncate_excerpt(query, EXPLAIN_QUESTION_CHARS);
    if question_capped.chars().count() < query.chars().count() {
        evidence.gaps.push(Gap {
            kind: GAP_TRUNCATED.to_string(),
            detail: format!(
                "question capped at {EXPLAIN_QUESTION_CHARS} chars for the prompt; full question stays in provenance"
            ),
        });
    }
    let (mut evidence_text, dropped, retained_rows) = match &evidence.card_text {
        Some(card) => {
            let capped = crate::decision::truncate_excerpt(card, EXPLAIN_EVIDENCE_BUDGET_CHARS);
            let cut = capped.len() < card.len();
            // An orientation answer cites the files the card was read
            // from; without them the model invents a heading to cite.
            let sources = if evidence.card_files.is_empty() {
                String::new()
            } else {
                format!(
                    "\nCard sources (cite these, e.g. [{}]): {}\n",
                    evidence.card_files[0],
                    evidence.card_files.join(", ")
                )
            };
            (format!("{capped}{sources}"), usize::from(cut), Vec::new())
        }
        None => {
            let (text, dropped, ids) = pack_evidence(&prompt_rows);
            (text, dropped, ids)
        }
    };
    // Envelope overhead for the joint cap: format with empty evidence
    // and measure, so docs fit the remainder whole.
    let overhead = user_message(
        &question_capped,
        intent,
        &evidence.scope,
        &evidence.domain,
        "",
    )
    .len();
    let docs_room = USER_MESSAGE_CAP
        .saturating_sub(overhead)
        .saturating_sub(evidence_text.len())
        .saturating_sub(1);
    let docs_budget = docs_room.min(EXPLAIN_DOC_BUDGET_CHARS);
    // Documentation sections join the prompt under their own budget, so
    // prose can cite `file :: heading` the same way it cites code rows.
    // Whole sections only; a cut tail is omitted whole, never split.
    let (docs_text, docs_cut, retained_docs) = if evidence.docs.is_empty() {
        (String::new(), false, Vec::new())
    } else if docs_budget == 0 {
        (String::new(), true, Vec::new())
    } else {
        pack_docs(&evidence.docs, docs_budget)
    };
    if docs_cut {
        evidence.gaps.push(Gap {
            kind: GAP_TRUNCATED.to_string(),
            detail: format!(
                "documentation block capped at {docs_budget} chars for the prompt; whole sections only"
            ),
        });
    }
    let mut sent_keys: Vec<String> = retained_rows;
    if evidence.card_text.is_some() {
        sent_keys.extend(evidence.answer_keys.iter().cloned());
    }
    sent_keys.extend(retained_docs.iter().cloned());
    sent_keys.sort();
    sent_keys.dedup();
    if !docs_text.is_empty() {
        evidence_text = format!("{evidence_text}\n{docs_text}");
    }
    if dropped > 0 {
        evidence.gaps.push(Gap {
            kind: GAP_TRUNCATED.to_string(),
            detail: format!("{dropped} evidence row(s) beyond the prompt budget"),
        });
    }
    debug_emit(
        config.recall.debug_flow,
        "prompt.pack",
        &question_capped,
        &[
            ("retained", sent_keys.join(",")),
            ("evidence_chars", evidence_text.len().to_string()),
            ("question_capped", question_capped.len().to_string()),
        ],
    );
    let Synthesis { body, model, gap } = synthesize(
        config,
        &question_capped,
        intent,
        &evidence.scope,
        &evidence.domain,
        &evidence_text,
        &sent_keys,
        &evidence.items,
        &evidence.docs,
        &evidence.card_files,
        &fallback,
    );
    // Sufficiency is not correctness, and this is not a correctness gate:
    // it only refuses to narrate when no served row even names what was
    // asked about. Citations can be valid while answering nothing (the
    // model cites what it was shown), so prose over a pool that never
    // names the subject reads as an answer without being one. Lists, file
    // indexes, caller answers, card answers, and documentation answers
    // are all exempt: each is the answer by construction, not a narrative
    // over the pool.
    if model.is_some()
        && evidence.card_text.is_none()
        && evidence.docs.is_empty()
        && !evidence.items.is_empty()
        && !pool_names_subject(&evidence.items, &terms)
    {
        return (
            fallback,
            None,
            Some(Gap {
                kind: "synthesis-withheld".to_string(),
                detail: "no served row names the question subject; prose withheld, digest served"
                    .to_string(),
            }),
        );
    }
    (body, model, gap)
}

/// True when at least one served row names the question's subject in its
/// symbol, edges, or doc comment — the shared subject-coverage question,
/// asked per row. A row can ground query terms through its signature
/// while answering nothing; naming is the stricter, subject-side bar.
fn pool_names_subject(items: &[evidence::EvidenceItem], terms: &[String]) -> bool {
    items.iter().any(|item| {
        row_names_subject(
            terms,
            &GroundedHit {
                id: item.symbol_id.to_string(),
                name: item.symbol.clone(),
                content: String::new(),
                doc: item.doc.clone(),
                vector_score: None,
                edge_names: [item.callers.clone(), item.callees.clone()].concat(),
            },
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_marker_probes_free_and_creates_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = crate::Settings {
            index_path: dir.path().join("missing-index"),
            ..Default::default()
        };
        let before = settings.index_path.join("indexing.lock");
        assert!(!before.exists());
        assert!(matches!(
            probe_activity(&settings),
            crate::io::file_lock::ProbeOutcome::Free
        ));
        assert!(
            !before.exists(),
            "probe must not create the marker or its parent"
        );
    }

    #[test]
    fn directory_marker_probes_io_with_distinct_refusal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = crate::Settings {
            index_path: dir.path().to_path_buf(),
            ..Default::default()
        };
        std::fs::create_dir_all(activity_lock_path(&settings)).expect("directory marker");
        match probe_activity(&settings) {
            crate::io::file_lock::ProbeOutcome::Io { error } => {
                let text = io_message(&error);
                assert!(text.contains(&error));
                assert!(!text.contains("still running"));
            }
            other => panic!("directory marker must probe Io, got {other:?}"),
        }
        assert!(!activity_present(&settings));
    }

    #[test]
    fn prepared_seam_preserves_serving_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = crate::Settings {
            index_path: dir.path().join("index"),
            workspace_root: None,
            ..Default::default()
        };
        let indexer = crate::indexing::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds");
        let args = ExplainArgs {
            query: vec!["flibbertigibbet wobble quark".to_string()],
            json: true,
            plan_only: false,
            limit: None,
            no_chat: true,
            trace: false,
        };
        let direct = answer_without_vector_precondition(&args, &indexer).expect("direct serves");
        let prepared =
            prepare_collected(&args, &indexer, false).expect("prepare collects owned evidence");
        // The facade is no longer needed: finishing uses only the snapshot.
        drop(indexer);
        let finished = finish_prepared(&args, prepared).expect("finish composes");
        let direct_body = match direct.body {
            ExplainBody::Json(text) => text,
            ExplainBody::Markdown(text) => text,
        };
        let finished_body = match finished.body {
            ExplainBody::Json(text) => text,
            ExplainBody::Markdown(text) => text,
        };
        assert_eq!(direct_body, finished_body, "seam is byte-identical");
        assert_eq!(direct.notes, finished.notes);
    }
}
