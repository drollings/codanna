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
pub mod retrieval;
pub mod service;
pub mod snippet;
pub mod synthesize;

pub use plan::{ExplainPlan, intent_label, plan, planned_searches, render_json, render_text};

use std::sync::Arc;

pub use service::ExplainService;

use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::io::ExitCode;
use crate::query::classify;

use evidence::{EXPLAIN_DEFAULT_LIMIT, EXPLAIN_MAX_ITEMS, Evidence};
use render::{render_answer_json, render_markdown};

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

/// Run the explain command through the generic grounded engine:
/// plan, shared retrieval, adapter policies, synthesis, render.
pub fn run(args: ExplainArgs, indexer: &IndexFacade) -> ExitCode {
    render_outcome(&args, answer_generic_blocking(&args, indexer))
}

/// Print one structured answer exactly like serving paths do.
fn render_outcome(args: &ExplainArgs, outcome: Result<ExplainOutput, String>) -> ExitCode {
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

/// Deterministic fixture runner: same rendering without the vector
/// precondition. Tests covering recall, synthesis, and rendering opt in
/// explicitly; serving paths always use `run`.
#[doc(hidden)]
pub fn run_without_vector_precondition(args: ExplainArgs, indexer: &IndexFacade) -> ExitCode {
    render_outcome(
        &args,
        answer_generic_without_vector_precondition_blocking(&args, indexer),
    )
}

/// Answer a question without printing: the shared pipeline behind the CLI
/// and the MCP `explain` tool. `Err` carries the one-line diagnostic the
/// CLI prints as `Error: {detail}` and MCP returns as a tool error.
pub fn answer(args: &ExplainArgs, indexer: &IndexFacade) -> Result<ExplainOutput, String> {
    answer_generic_blocking(args, indexer)
}

/// Generic-engine answer.
///
/// Runs the same question exclusively through `GroundedEngine` with live
/// retrieval sources plus adapter projection/rank/grounding/docs/
/// substantiation/fallback policies, then maps back to the render
/// `Answer` shape. Vector gate and plan-only behave as serving always
/// has.
pub async fn answer_generic(
    args: &ExplainArgs,
    indexer: &IndexFacade,
) -> Result<ExplainOutput, String> {
    let service = Arc::new(ExplainService::default());
    answer_generic_with_service(args, indexer, service).await
}

/// Answer through a caller-owned shared explain service.
pub async fn answer_generic_with_service(
    args: &ExplainArgs,
    indexer: &IndexFacade,
    service: Arc<ExplainService>,
) -> Result<ExplainOutput, String> {
    answer_generic_with_vector_check(args, indexer, true, service).await
}

/// Deterministic generic seam without the vector precondition (hermetic
/// live tests: temp workspace, lexical only, zero dials).
#[doc(hidden)]
pub async fn answer_generic_without_vector_precondition(
    args: &ExplainArgs,
    indexer: &IndexFacade,
) -> Result<ExplainOutput, String> {
    answer_generic_without_vector_precondition_with_service(
        args,
        indexer,
        Arc::new(ExplainService::default()),
    )
    .await
}

/// Deterministic seam sharing a caller-owned service.
pub async fn answer_generic_without_vector_precondition_with_service(
    args: &ExplainArgs,
    indexer: &IndexFacade,
    service: Arc<ExplainService>,
) -> Result<ExplainOutput, String> {
    answer_generic_with_vector_check(args, indexer, false, service).await
}

async fn answer_generic_with_vector_check(
    args: &ExplainArgs,
    indexer: &IndexFacade,
    enforce_vectors: bool,
    service: Arc<ExplainService>,
) -> Result<ExplainOutput, String> {
    use crate::grounding_adapter::live as generic_live;
    let query = args.query.join(" ");
    if query.trim().is_empty() {
        return Err("explain requires a question".to_string());
    }
    if args.plan_only {
        // Plan-only never touches the index or sources: the pure planner
        // runs through the generic engine, then the adapter renderer maps
        // back to the native plan twins.
        let query_text = query.clone();
        let terms: Vec<String> = Vec::new();
        let generic_query =
            crate::grounding_adapter::planner::to_generic_query(&query_text, &terms);
        let engine = fluent_grounding::grounded::GroundedEngine::builder()
            .planner(
                std::sync::Arc::new(crate::grounding_adapter::planner::CodannaPlanner::new())
                    as std::sync::Arc<dyn fluent_grounding::grounded::Planner>,
            )
            .build()
            .map_err(|error| format!("generic plan failed: {error}"))?;
        let generic_plan = engine
            .plan(&generic_query)
            .map_err(|error| format!("generic plan failed: {error:?}"))?;
        let native_plan = crate::cli::commands::explain::plan::plan(&args.query)?;
        let (json_body, text_body) =
            crate::grounding_adapter::render::render_native_plan_twins_with_searches(
                &generic_plan,
                &native_plan.planned_searches,
            );
        let body = if args.json {
            ExplainBody::Json(json_body)
        } else {
            ExplainBody::Markdown(text_body)
        };
        return Ok(ExplainOutput {
            body,
            notes: Vec::new(),
        });
    }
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
    let verdict = classify(&query);
    let planned = plan(&args.query)?;
    let limit = args
        .limit
        .unwrap_or(EXPLAIN_DEFAULT_LIMIT)
        .clamp(1, EXPLAIN_MAX_ITEMS);
    let settings = Arc::clone(indexer.settings());
    let facade_arc: Arc<IndexFacade> = Arc::new(shared_serving_facade(indexer));
    // Model legs mirror native gating: judgment runs whenever the decision
    // backend is usable (it never generates prose); chat legs run unless
    // `--no-chat` skips them. Stages self-gate to zero dials when their
    // backends are missing or misconfigured.
    let with_judgment = true;
    let with_chat = !args.no_chat;
    let (native_answer, generic_answer, calls, latency_ms) =
        generic_live::answer_live_generic_with_service(
            &query,
            verdict.intent,
            &planned,
            facade_arc,
            Arc::clone(&settings),
            limit,
            args.no_chat,
            with_judgment,
            with_chat,
            service,
        )
        .await?;
    let _ = (calls, latency_ms);
    let declined = generic_answer
        .gaps
        .iter()
        .any(|gap| gap.kind.as_str() == "choice-declined");
    // The notes channel names *judgment* degradation exactly like
    // native (whose flag is set only by the advisory judge). The
    // engine-wide degraded flag also trips on rerank/refine/source
    // faults, which would over-claim "no usable verdicts" whenever any
    // other leg hiccuped — key off the judgment audits instead.
    let judgment_degraded = generic_answer
        .provenance
        .judgments
        .iter()
        .any(|audit| audit.degraded);
    let notes = crate::grounding_adapter::answer::capability_notes(
        &settings,
        judgment_degraded,
        declined,
        args.no_chat,
    );
    Ok(finish_native_from_generic(args, native_answer, notes))
}

/// Blocking wrapper for sync CLI call sites.
///
/// The CLI entry runs inside the process runtime, where a bare
/// `handle.block_on` on a current-thread runtime panics and a fresh
/// current-thread runtime would strand nested sync bridges (the
/// semantic embed path blocks synchronously inside retrieval). The
/// shared runtime kernel owns this boundary: inside the multi-thread
/// runtime it bridges via `block_in_place` exactly like the native
/// sync path, and outside any runtime it drives the shared runtime.
pub fn answer_generic_blocking(
    args: &ExplainArgs,
    indexer: &IndexFacade,
) -> Result<ExplainOutput, String> {
    common_core::runtime::block_on(answer_generic(args, indexer))
}

/// Blocking without-vector-precondition seam for hermetic tests.
#[doc(hidden)]
pub fn answer_generic_without_vector_precondition_blocking(
    args: &ExplainArgs,
    indexer: &IndexFacade,
) -> Result<ExplainOutput, String> {
    common_core::runtime::block_on(answer_generic_without_vector_precondition(
        args, indexer,
    ))
}

/// Render a generic-backed native answer with the native twins + notes.
///
/// Notes mirror the native capability channel (same probes, same lines),
/// computed from the generic provenance by the caller.
fn finish_native_from_generic(
    args: &ExplainArgs,
    answer: crate::cli::commands::explain::render::Answer,
    notes: Vec<String>,
) -> ExplainOutput {
    let body = if args.json {
        ExplainBody::Json(render_answer_json(&answer).to_string())
    } else {
        ExplainBody::Markdown(render_markdown(&answer, args.trace))
    };
    ExplainOutput { body, notes }
}

/// Shared serving facade for live generic sources.
///
/// `IndexFacade` is not `Clone`; live sources hold `Arc<IndexFacade>`.
/// Serving reads are read-only, so the generic bridge shares the
/// underlying document index and serving backends (semantic search,
/// embedding pool) with the caller's facade via `from_components` +
/// `share_serving_backends` instead of re-opening the on-disk index.
/// The pipeline is freshly constructed over the same settings (serving
/// never mutates through it). No reindex, no writes.
fn shared_serving_facade(indexer: &IndexFacade) -> IndexFacade {
    let settings = Arc::clone(indexer.settings());
    let pipeline = crate::indexing::Pipeline::with_settings(Arc::clone(&settings));
    let mut facade = IndexFacade::from_components(
        Arc::clone(indexer.document_index()),
        pipeline,
        None,
        settings,
    );
    facade.share_serving_backends(indexer);
    facade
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
    answer_generic_without_vector_precondition_blocking(args, indexer)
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
}
