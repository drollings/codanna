//! Live answer orchestration: shared retrieval through the generic engine,
//! bounded model legs, and answer projection handoff.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use fluent_grounding::grounded::{EvidenceSource, GroundedConfig, GroundedEngine, Query};

use crate::explain::adapter::context::RequestContext;

use super::adapter::CodannaDomainAdapter;
use super::chat::configured_chat_stage;
use super::sources::{
    CodannaRetrievalSource, MAX_RESCUE_NEW, RankedCandidates, RescueRecallSource, RetrievalSource,
    frozen_rank_context, remember_candidates,
};

/// Full live answer exclusively through the generic engine.
///
/// Flow: vector gate (same as native) → one shared retrieval → request
/// context → generic engine (plan/rank/grounding/arbitration/
/// substantiation/fallback + optional judgment/chat) → answer projection
/// twins. `allow_model=false` + no chat + no stages gives a
/// deterministic zero-dial live test; enabling stages adds governed dials.
#[allow(clippy::too_many_arguments)]
pub async fn answer_live_generic(
    query: &str,
    intent: crate::query::Intent,
    planned: &crate::explain::plan::ExplainPlan,
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    limit: usize,
    with_judgment: bool,
    with_chat: bool,
) -> Result<
    (
        crate::explain::render::Answer,
        fluent_grounding::grounded::GroundedAnswer,
        usize,
        u128,
    ),
    String,
> {
    answer_live_generic_with_service(
        query,
        intent,
        planned,
        facade,
        settings,
        limit,
        with_judgment,
        with_chat,
        Arc::new(crate::explain::ExplainService::default()),
    )
    .await
}

/// Full live answer through a caller-owned shared explain service.
#[allow(clippy::too_many_arguments)]
pub async fn answer_live_generic_with_service(
    query: &str,
    intent: crate::query::Intent,
    planned: &crate::explain::plan::ExplainPlan,
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    limit: usize,
    with_judgment: bool,
    with_chat: bool,
    service: Arc<crate::explain::ExplainService>,
) -> Result<
    (
        crate::explain::render::Answer,
        fluent_grounding::grounded::GroundedAnswer,
        usize,
        u128,
    ),
    String,
> {
    let terms = planned.subject.clone();
    // Preserve the lexical literal/stem and vector pools through ranking.
    // The generic engine still enforces its independent source byte ceiling.
    let config = GroundedConfig {
        max_records: limit.clamp(1, crate::explain::evidence::EXPLAIN_MAX_ITEMS),
        max_records_per_source: 3 * crate::explain::evidence::EXPLAIN_RECALL_DEPTH
            + crate::explain::evidence::EXPLAIN_GRAPH_ROWS
            + crate::explain::evidence::EXPLAIN_NAME_ROWS,
        ..GroundedConfig::default()
    };
    let config_answer_budget_ms = config.answer_timeout_ms;
    let generic_query = Query::new(query.to_string()).with_terms(terms.clone());
    let generic_plan = <crate::explain::adapter::planner::CodannaPlanner as fluent_grounding::grounded::Planner>::plan(
        &crate::explain::adapter::planner::CodannaPlanner::new(),
        &generic_query,
    )
    .map_err(|error| error.to_string())?;
    let started = std::time::Instant::now();
    let abort = fluent_concurrency::stream::StreamAbort::new();
    let deadline =
        std::time::Instant::now() + std::time::Duration::from_millis(config.answer_timeout_ms);
    let calls = Arc::new(AtomicUsize::new(0));
    let bundle_slot = Arc::new(std::sync::Mutex::new(None));
    let retrieval_source_base = CodannaRetrievalSource::new(
        Arc::clone(&service),
        Arc::clone(&facade),
        Arc::clone(&settings),
        intent,
        query.to_string(),
        limit,
        Arc::clone(&calls),
        bundle_slot,
    );
    let retrieval_source = Arc::new(retrieval_source_base);
    let lookup_control = fluent_grounding::grounded::LookupControl {
        abort: abort.clone(),
        deadline: Some(deadline),
        max_response_bytes: config.max_response_bytes,
        max_gap_bytes: usize::MAX,
        max_payload_bytes: config.max_payload_bytes,
    };
    let prepared = fluent_grounding::grounded::prepare_evidence(
        &generic_plan,
        crate::explain::adapter::planner::RETRIEVAL_LOOKUP,
        Arc::clone(&retrieval_source) as Arc<dyn EvidenceSource>,
        fluent_grounding::grounded::EvidenceLimits::from_config(&config, None),
        lookup_control,
    )
    .await
    .map_err(|error| error.to_string())?;
    let bundle = retrieval_source
        .bundle()
        .ok_or_else(|| "retrieval produced no bundle".to_string())?;
    let rank_context = frozen_rank_context(&bundle, &generic_plan.query, &settings);
    let mut context = RequestContext::from_plan_and_bundle(planned, &bundle, &settings, with_chat);
    let branch_context = crate::explain::docs::branch_context_summary(&context.doc_branches);
    let anchored = !bundle.investigation.targets.is_empty();
    let literal_lookup =
        crate::query::interpret_structure(query).operation == crate::query::Operation::Lookup;
    let analysis = super::super::analysis::AnalysisSlot::default();
    let decision_hint = decision_context_hint(planned, &context, &bundle);
    let ranked_candidates = RankedCandidates::default();
    remember_candidates(&ranked_candidates, bundle.rows.iter().map(|(item, _)| item));
    // Model legs mirror the native gates: judgment and choice run only
    // when the caller enables them (`with_judgment`) and the pool would be
    // judged natively.
    let judgeable = with_judgment
        && bundle.facts.scope != "file"
        && bundle.card_text.is_none()
        && bundle.facts.card_text.is_none()
        && intent != crate::query::Intent::Orientation
        && !bundle.head_complete
        && (!anchored
            || bundle.facts.list_only
            || (intent == crate::query::Intent::Definition && !literal_lookup));
    let mut judge_settings = (*settings).clone();
    judge_settings.models.decision.timeout_ms = crate::decision::bounded_judge_timeout_ms(
        settings.models.decision.timeout_ms,
        config.answer_timeout_ms,
    );
    let relevance_authority = if judgeable {
        super::super::decision::relevance_authority(&judge_settings)
    } else {
        None
    };
    let suppress_authority = relevance_authority
        .clone()
        .filter(|_| settings.models.decision_gates.suppress);
    let demote_authority = relevance_authority
        .clone()
        .filter(|_| settings.models.decision_gates.demote);
    if let Some(authority) = relevance_authority.as_ref()
        && (suppress_authority.is_some() || demote_authority.is_some())
    {
        context.judge_auth = Some(format!(
            "calibrated: {} authorized (act={:.2}, review={:.2}); demote/suppress through earned thresholds",
            authority.point.id(),
            authority.act,
            authority.review
        ));
    }
    let judgment_stage = if judgeable {
        super::super::decision::judgment_stage_with_authority(
            &judge_settings,
            Arc::clone(&service),
            Some(Arc::clone(&analysis)),
            Some(decision_hint.clone()),
            context.doc_branches.clone(),
            suppress_authority,
        )
    } else {
        None
    };
    let choiceable = judgeable
        && (bundle.facts.recall_rung.is_some() || bundle.facts.list_only)
        && bundle.rows.len() > 1;
    let choice_stage = if choiceable {
        super::super::decision::choice_stage_with_context(
            &judge_settings,
            bundle.facts.list_only,
            Some(Arc::clone(&analysis)),
            Some(decision_hint.clone()),
            context.doc_branches.clone(),
            Arc::clone(&service),
        )
    } else {
        None
    };
    let doc_synthesis_eligible =
        settings.recall.doc_synthesis && (!bundle.docs.is_empty() || context.scope == "document");
    let chat_eligible = with_chat
        && ((context.scope != "document"
            && (!anchored || matches!(intent, crate::query::Intent::Conceptual)))
            || doc_synthesis_eligible);
    let chat_stage = if chat_eligible {
        configured_chat_stage(
            &settings,
            query,
            &planned.intent,
            &context.scope,
            &context.domain,
            context.list_only,
            &context.card_files,
            context.card_text.is_some(),
            branch_context.as_deref(),
        )
        .map(|stage| {
            Arc::new(stage.with_analysis(Arc::clone(&analysis)))
                as Arc<dyn fluent_grounding::grounded::GovernedChatStage>
        })
    } else {
        None
    };
    let serving_chat_built = chat_stage.is_some();
    let rescue_enabled = !anchored && serving_chat_built && !bundle.head_complete;
    let mut sources: Vec<(String, Arc<dyn EvidenceSource>)> = vec![(
        crate::explain::adapter::planner::RETRIEVAL_LOOKUP.to_string(),
        Arc::clone(&retrieval_source) as Arc<dyn EvidenceSource>,
    )];
    let (rescue, rescue_context, post_rescue_judgment) = if rescue_enabled {
        sources.push((
            "rescue-recall".to_string(),
            Arc::new(RescueRecallSource {
                facade: Arc::clone(&facade),
                settings: Arc::clone(&settings),
                limit,
                calls: Arc::clone(&calls),
                service: Arc::clone(&service),
                candidates: Arc::clone(&ranked_candidates),
            }) as Arc<dyn EvidenceSource>,
        ));
        (
            Some(fluent_grounding::grounded::RescueConfig::new(
                Arc::new(crate::explain::adapter::rescue::CodannaRescueTrigger),
                Arc::new(crate::explain::adapter::rescue::CodannaRescueMapper),
                MAX_RESCUE_NEW,
            )),
            Some(Arc::new(super::super::rescue::InvestigationRescueContext(
                bundle.docs.clone(),
            ))
                as Arc<dyn fluent_grounding::grounded::RescueContext>),
            true,
        )
    } else {
        (None, None, false)
    };
    let refiner_terms = crate::explain::evidence::order_terms(query);
    let refiner_impl = Arc::new(
        crate::explain::adapter::refine::CodannaRefiner::new(
            Arc::clone(&facade),
            Arc::clone(&settings),
            refiner_terms,
            bundle.facts.scope != "file" && !bundle.facts.list_only,
        )
        .with_service(Arc::clone(&service)),
    );
    let mut adapter = CodannaDomainAdapter {
        rank: Arc::new(crate::explain::adapter::rank::InvestigationRank {
            anchors: bundle
                .investigation
                .targets
                .iter()
                .map(|target| target.symbol_id)
                .collect(),
            document_links: bundle
                .investigation
                .document_links
                .iter()
                .map(|link| link.symbol_id)
                .collect(),
            prefer_production: !crate::query::query_asks_for_tests(&terms),
            is_test_attribution: settings.recall.is_test_attribution,
            context: Some(Arc::clone(&rank_context)),
            conceptual_demotion: settings.recall.conceptual_demotion,
            dominant_file_boost: settings.recall.dominant_file_boost,
            cluster_boost: settings.recall.cluster_boost,
            cluster_subject: settings.recall.cluster_subject,
            leg_agreement: settings.recall.leg_agreement,
            domain_funnel: settings.recall.domain_funnel,
            cluster_mid: settings.recall.cluster_mid,
            judge_demote: demote_authority
                .as_ref()
                .map(|authority| (authority.act, authority.review)),
        }),
        sources,
        terms: crate::explain::docs::required_terms(query),
        document_path: context.scope == "document",
        refiner: Some(
            Arc::clone(&refiner_impl) as Arc<dyn fluent_grounding::grounded::EvidenceRefiner>
        ),
        enricher: Some(refiner_impl as Arc<dyn fluent_grounding::grounded::EvidenceEnricher>),
        fallback: Arc::new(
            crate::explain::adapter::answer::CodannaFallbackBodyPolicy::from_context(&context),
        ) as Arc<dyn fluent_grounding::grounded::FallbackBodyPolicy>,
        judgment: judgment_stage,
        choice: choice_stage,
        chat: chat_stage,
        rescue,
        rescue_context,
        post_rescue_judgment,
        doctrine_abstained: bundle.facts.doctrine_abstained,
        doctrine_reasons: bundle.facts.doctrine_reasons.clone(),
        prose_gate: settings.recall.prose_gate,
        docs_scope: context.scope.clone(),
        docs_list_only: context.list_only,
        docs_card_present: context.card_text.is_some(),
        docs_section_expansion: settings.documents.explain_section_expansion,
        rank_context_override: None,
    };
    let has_models =
        adapter.chat.is_some() || adapter.judgment.is_some() || adapter.choice.is_some();
    let working_deadline = if has_models {
        deadline - std::time::Duration::from_secs(3)
    } else {
        deadline
    };
    let engine = build_engine(adapter.clone(), config.clone())?;
    let result = engine
        .answer_with_prepared(
            generic_query.clone(),
            fluent_grounding::grounded::AnswerControls::new()
                .with_abort(abort.clone())
                .with_deadline(working_deadline),
            prepared,
        )
        .await;
    let generic = match result {
        Err(fluent_grounding::grounded::EngineError::Timeout) if has_models => {
            let lookup = crate::explain::adapter::planner::RETRIEVAL_LOOKUP;
            adapter.sources = vec![(
                lookup.to_string(),
                Arc::new(RetrievalSource::new(
                    lookup,
                    Arc::clone(&bundle),
                    Arc::clone(&calls),
                )),
            )];
            adapter.judgment = None;
            adapter.choice = None;
            adapter.chat = None;
            adapter.rescue = None;
            adapter.rescue_context = None;
            adapter.post_rescue_judgment = false;
            adapter.refiner = None;
            adapter.enricher = None;
            let mut answer = build_engine(adapter, config)?
                .answer_with_controls(
                    generic_query,
                    fluent_grounding::grounded::AnswerControls::new().with_deadline(deadline),
                )
                .await
                .map_err(|error| error.to_string())?;
            answer.provenance.degraded = true;
            answer.gaps.push(fluent_grounding::grounded::Gap::new(
                fluent_grounding::grounded::GapKind::new("model-deadline"),
                "The model-assisted pass reached its time budget; serving first-pass evidence with its original freshness labels, without source enrichment.",
            ));
            answer
        }
        other => other.map_err(|error| error.to_string())?,
    };
    let latency_ms = started.elapsed().as_millis();
    let calls_n = calls.load(Ordering::SeqCst);
    let mut native = crate::explain::adapter::answer::map_answer(&generic, &context, planned);
    native.investigation = bundle.investigation.clone();
    native.investigation.deadline_ms = config_answer_budget_ms;
    native.investigation.elapsed_ms = latency_ms;
    native.investigation.acquisition_calls = calls_n;
    native.investigation.selection = generic.provenance.selection.clone();
    native.investigation.judgments = generic.provenance.judgments.clone();
    native.investigation.analyst = common_core::sync::lock(&analysis).clone();
    {
        let candidates = common_core::sync::lock(&ranked_candidates);
        let served_ids: std::collections::HashSet<String> = generic
            .records
            .iter()
            .map(|record| record.id.as_str().to_string())
            .collect();
        native
            .investigation
            .omitted_candidates
            .retain(|candidate| !served_ids.contains(&candidate.evidence_id));
        let mut omitted_ids: std::collections::HashSet<String> = native
            .investigation
            .omitted_candidates
            .iter()
            .map(|candidate| candidate.evidence_id.clone())
            .collect();
        native.investigation.omitted_candidates.extend(
            generic
                .provenance
                .selection
                .trimmed_record_ids
                .iter()
                .filter_map(|id| candidates.get(id.as_str()).cloned())
                .filter(|candidate| omitted_ids.insert(candidate.evidence_id.clone())),
        );
        crate::explain::investigation::sort_omitted_candidates(
            &mut native.investigation.omitted_candidates,
        );
    }
    // Shadow analyst-probe lane: one bounded governed chat turn, validated
    // probes executed through bounded core reads, telemetry only via the
    // existing debug channel. Never mutates the served answer or byte twin.
    // Eligibility keys off the shared chat execution plan plus whether a
    // serving chat stage was actually constructed for this request: a
    // configured/explicit chat request that built no serving stage (for
    // example an anchored definition route) still reaches the shadow
    // lane, while a built serving stage suppresses it with a trace-only
    // diagnostic so no second model turn ever runs.
    let chat_plan = crate::explain::ChatExecutionPlan::resolve(&settings, with_chat);
    if chat_plan.shadow_may_run(settings.recall.analyst_probes_shadow, serving_chat_built) {
        let _ = crate::explain::shadow_probe::run_shadow_probe_lane(
            Arc::clone(&facade),
            Arc::clone(&settings),
            Arc::clone(&service),
            query,
            &decision_hint,
            &context.doc_branches,
            &native.evidence,
            &native.docs,
            intent,
            limit,
            deadline,
            abort.clone(),
            Arc::clone(&calls),
        )
        .await;
    } else if settings.recall.analyst_probes_shadow && serving_chat_built {
        crate::query::debug_emit(
            settings.recall.debug_flow,
            "analyst.probes.shadow",
            query,
            &[
                ("dialed", "false".to_string()),
                ("skipped", "serving-chat-stage-present".to_string()),
            ],
        );
    }
    Ok((native, generic, calls_n, latency_ms))
}

/// Bounded deterministic context summary handed to the decision stages.
///
/// Carries route facts and served documentation branch citations so the
/// decision model can tell code, documentation, and route scope apart when
/// the chat analyst has not supplied (or before it supplies) a hypothesis.
fn decision_context_hint(
    planned: &crate::explain::plan::ExplainPlan,
    context: &RequestContext,
    bundle: &crate::explain::retrieval::RetrievalBundle,
) -> String {
    let mut out = format!(
        "intent={}; scope={}; domain={}; terms={}; candidates={}",
        planned.intent,
        context.scope,
        context.domain,
        planned.subject.join(","),
        bundle.rows.len()
    );
    if !bundle.rows.is_empty() {
        let top: Vec<String> = bundle
            .rows
            .iter()
            .take(3)
            .map(|(item, _)| crate::query::citation_label(&item.file, &item.symbol))
            .collect();
        out.push_str(&format!("; top=[{}]", top.join(" | ")));
    }
    if !bundle.docs.is_empty() {
        let docs: Vec<String> = bundle
            .docs
            .iter()
            .take(3)
            .map(crate::explain::docs::DocSection::citation)
            .collect();
        out.push_str(&format!("; docs=[{}]", docs.join(" | ")));
    }
    crate::decision::truncate_excerpt(&out, 320)
}

fn build_engine(
    adapter: CodannaDomainAdapter,
    config: GroundedConfig,
) -> Result<GroundedEngine, String> {
    GroundedEngine::builder()
        .adapter(Arc::new(adapter))
        .without_chat_reranker()
        .consistent_round(true)
        .lookup_timeout_ms(Some(3_000))
        .config(config)
        .build()
        .map_err(|error| error.to_string())
}
