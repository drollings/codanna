//! Explain feature: locally orchestrated codebase answers, read-only.
//!
//! Pipeline: classify intent → resolve or recall evidence → advisory
//! judge (shadow only) → model prose when configured and cited, else
//! deterministic digest. Nothing here edits, persists, or reindexes.

pub mod adapter;
pub mod admission;
pub mod docs;
pub mod evidence;
pub mod investigation;
pub mod plan;
pub mod policy;
pub(crate) mod project;
pub mod project_intro;
pub mod prose;
pub mod rank;
pub mod render;
pub mod retrieval;
pub mod shadow_probe;
pub mod snippet;
pub mod source_policy;
pub mod syntax;
pub mod synthesize;
pub mod vectors_gate;

pub use plan::{
    ExplainPlan, intent_label, plan, plan_with_gates, plan_with_intent, plan_with_recall_config,
    planned_searches, render_json, render_text,
};
// The pure routing helpers stay exported through `query`; plan re-exports
// their planning wrappers for callers that classify with settings.

use std::sync::Arc;

pub use admission::ExplainService;
pub use vectors_gate::{
    GateDecision, INDEX_ACTIVITY_WAIT, activity_lock_path, activity_present, activity_wait_refusal,
    gate_decision, probe_activity, refusal_for_gate, vectors_gate, vectors_gate_with_deadline,
    wait_for_activity,
};

use crate::indexing::IndexFacade;

use evidence::{EXPLAIN_DEFAULT_LIMIT, EXPLAIN_MAX_ITEMS, Evidence};
use render::{
    presentation_policy, render_answer_json_with_policy_and_trace, render_markdown_with_policy,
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
    /// Enable the chat model stages when configured; callers resolve the
    /// default from configured `[models.chat]` availability (true when
    /// configured, false otherwise). Closed decision verdicts still run
    /// when configured.
    pub chat: bool,
    /// Include routing and judge provenance.
    pub trace: bool,
    /// Deprecated no-op (the drill-down loop was retired); accepted
    /// for caller compatibility and ignored — single pass always serves.
    pub rounds: Option<usize>,
    /// Deprecated no-op (see `rounds`).
    pub round_chars: Option<usize>,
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

/// Default chat-stage availability from configuration: true only when a
/// usable `[models.chat]` endpoint is configured. CLI and MCP callers
/// resolve this before constructing `ExplainArgs` so `--chat` can be the
/// only flag.
#[must_use]
pub fn chat_configured(settings: &crate::config::Settings) -> bool {
    crate::explain::synthesize::chat_usable(settings)
}

/// One shared chat execution plan for every explain surface (CLI, MCP,
/// and the serving adapter). Resolves the serving-chat request once:
/// explicit `--chat` wins, otherwise a usable configured
/// `[models.chat]` endpoint enables the serving stages. The shadow
/// analyst lane keys off this plan plus whether a serving stage was
/// actually constructed for the request — never off the request flag
/// alone — so at most one governed chat turn runs per answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatExecutionPlan {
    /// Serving chat stages were requested (explicit flag or configured
    /// endpoint availability).
    pub serving_requested: bool,
    /// A usable governed chat transport exists in configuration.
    pub transport_usable: bool,
}

impl ChatExecutionPlan {
    /// Resolve from settings and the caller's explicit chat request.
    #[must_use]
    pub fn resolve(settings: &crate::config::Settings, explicit_chat: bool) -> Self {
        let transport_usable = chat_configured(settings);
        Self {
            serving_requested: explicit_chat || transport_usable,
            transport_usable,
        }
    }

    /// Shadow-lane eligibility: gate on, transport usable, and no
    /// serving chat stage was constructed for this request. When a
    /// serving stage exists the lane must not add a second turn.
    #[must_use]
    pub fn shadow_may_run(&self, gate_on: bool, serving_stage_built: bool) -> bool {
        gate_on && self.transport_usable && !serving_stage_built
    }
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
    use crate::explain::adapter::live as generic_live;
    let query = args.query.join(" ");
    if query.trim().is_empty() && !args.plan_only {
        let answer = crate::explain::project_intro::project_intro_answer(indexer.settings());
        return Ok(finish_native_from_generic_with_concise(
            args,
            answer,
            Vec::new(),
            indexer.settings().recall.concise_markdown,
            &indexer.settings().presentation,
        ));
    }
    if query.trim().is_empty() {
        return Err("explain requires a question".to_string());
    }
    const MAX_QUESTION_BYTES: usize = 8_192;
    if query.len() > MAX_QUESTION_BYTES {
        return Err(format!(
            "explain question exceeds the {MAX_QUESTION_BYTES}-byte request budget"
        ));
    }
    if args.plan_only {
        // Plan-only never touches the index or sources: the pure planner
        // runs through the generic engine, then the adapter renderer maps
        // back to the native plan twins.
        let query_text = query.clone();
        let terms: Vec<String> = Vec::new();
        let generic_query = crate::explain::adapter::planner::to_generic_query(&query_text, &terms);
        let engine = fluent_grounding::grounded::GroundedEngine::builder()
            .planner(
                std::sync::Arc::new(crate::explain::adapter::planner::CodannaPlanner::new())
                    as std::sync::Arc<dyn fluent_grounding::grounded::Planner>,
            )
            .build()
            .map_err(|error| format!("generic plan failed: {error}"))?;
        let generic_plan = engine
            .plan(&generic_query)
            .map_err(|error| format!("generic plan failed: {error:?}"))?;
        let native_plan =
            crate::explain::plan::plan_with_recall_config(&args.query, &indexer.settings().recall)?;
        let (json_body, text_body) =
            crate::explain::adapter::render::render_native_plan_twins_with_searches(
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
    let mut docs_only_bypass = false;
    if enforce_vectors {
        match gate_decision(indexer) {
            GateDecision::Ready => {}
            GateDecision::Wait => return Err(activity_wait_refusal(INDEX_ACTIVITY_WAIT)),
            other => {
                // Explicit documentation questions may serve from
                // available non-code sources without code vectors; every
                // other settled refusal keeps failing closed. The bypass
                // is named loudly below (gap + notes), never silent.
                if crate::explain::source_policy::documentation_bypass_eligible(
                    indexer.settings(),
                    &query,
                ) {
                    docs_only_bypass = true;
                } else if let Some(detail) = refusal_for_gate(other) {
                    return Err(detail);
                }
            }
        }
    }
    let settings = Arc::clone(indexer.settings());
    let intent_enabled = settings.recall.intent;
    let verdict = crate::query::classify_with_gates(
        &query,
        intent_enabled,
        settings.recall.orientation_artifact_guard,
    );
    let planned = plan_with_recall_config(&args.query, &settings.recall)?;
    let limit = args
        .limit
        .unwrap_or(EXPLAIN_DEFAULT_LIMIT)
        .clamp(1, EXPLAIN_MAX_ITEMS);
    let facade_arc: Arc<IndexFacade> = Arc::new(shared_serving_facade(indexer));
    // Model legs mirror native gating: judgment runs whenever the decision
    // backend is usable (it never generates prose); chat legs run only
    // when `--chat` enables them. Stages self-gate to zero dials when their
    // backends are missing or misconfigured.
    let with_judgment = true;
    let with_chat = args.chat;
    let (mut native_answer, generic_answer, calls, latency_ms) =
        generic_live::answer_live_generic_with_service(
            &query,
            verdict.intent,
            &planned,
            facade_arc,
            Arc::clone(&settings),
            limit,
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
    let mut notes = crate::explain::adapter::answer::capability_notes(
        &settings,
        judgment_degraded,
        declined,
        with_chat,
    );
    if docs_only_bypass {
        let facts = crate::explain::source_policy::AvailabilityFacts {
            document_store_exists: settings
                .index_path
                .join("documents/tantivy/meta.json")
                .exists(),
            ..Default::default()
        };
        let classified = crate::explain::source_policy::statuses(&settings, &facts, with_chat);
        notes.extend(crate::explain::source_policy::diminished_capability_notes(
            &classified,
        ));
        for gap in crate::explain::source_policy::degradation_gaps(&classified) {
            native_answer.gaps.push(crate::query::Gap {
                kind: gap.kind.as_str().to_string(),
                detail: gap.detail.clone(),
            });
        }
    }
    Ok(finish_native_from_generic_with_concise(
        args,
        native_answer,
        notes,
        settings.recall.concise_markdown,
        &settings.presentation,
    ))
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
    common_core::runtime::block_on(answer_generic_without_vector_precondition(args, indexer))
}

/// Render a generic-backed native answer with the native twins + notes.
///
/// Notes mirror the native capability channel (same probes, same lines),
/// computed from the generic provenance by the caller.
/// Finish step with the presentation gate resolved from settings:
/// `recall.concise_markdown` selects the bounded concise Markdown
/// policy; JSON rendering is identical either way.
fn finish_native_from_generic_with_concise(
    args: &ExplainArgs,
    answer: crate::explain::render::Answer,
    notes: Vec<String>,
    concise_markdown: bool,
    presentation: &crate::config::PresentationConfig,
) -> ExplainOutput {
    let policy = presentation_policy(concise_markdown, presentation);
    let body = if args.json {
        ExplainBody::Json(
            render_answer_json_with_policy_and_trace(&answer, &policy, args.trace).to_string(),
        )
    } else {
        ExplainBody::Markdown(render_markdown_with_policy(&answer, args.trace, &policy))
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
    served_row_labels(&evidence.items)
}

/// Served-row projection for label tallies: the one place label counts
/// are derived from the rows that actually serve, shared by native and
/// generic answer mapping so `row_labels`, `judged`, and per-row rungs
/// can never disagree with the served set.
#[must_use]
pub fn served_row_labels(
    items: &[crate::explain::evidence::EvidenceItem],
) -> std::collections::BTreeMap<String, usize> {
    let mut counts = std::collections::BTreeMap::new();
    for item in items {
        let label = item
            .judge
            .as_ref()
            .map(|mark| mark.label.as_str())
            .unwrap_or("unjudged");
        *counts.entry(label.to_string()).or_insert(0) += 1;
    }
    counts
}

/// Per-row rung labels in served order, derived from the served rows'
/// own marks (`deterministic` when unmarked). The served projection
/// behind `provenance.rungs` and `evidence[].rung` alike.
#[must_use]
pub fn served_rungs(items: &[crate::explain::evidence::EvidenceItem]) -> Vec<String> {
    items
        .iter()
        .map(|item| {
            item.judge
                .as_ref()
                .map(|mark| mark.rung.clone())
                .unwrap_or_else(|| "deterministic".to_string())
        })
        .collect()
}

/// Count of served rows carrying a usable verdict (`relevant`,
/// `partial`, or `irrelevant`) — judged rows, not judgment batches.
#[must_use]
pub fn judged_row_count(items: &[crate::explain::evidence::EvidenceItem]) -> usize {
    items
        .iter()
        .filter(|item| {
            item.judge.as_ref().is_some_and(|mark| {
                crate::explain::adapter::substantiation::is_verdict(&mark.label)
            })
        })
        .count()
}
