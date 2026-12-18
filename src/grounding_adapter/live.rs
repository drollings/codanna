//! Live Codanna adapter: retrieval-backed sources + generic engine.
//!
//! Serving path for `explain`: one shared retrieval per query, generic
//! engine orchestration with Codanna adapter policies, and answer twins
//! through the adapter projection. Enabling never changes the generic
//! crates (no `codanna` nouns in `fluent-*`).
//!
//! Design (DRY/SOLID, composable):
//! - One shared retrieval per query: `retrieval::retrieve_candidates`
//!   runs once and every planned lookup serves the same candidate
//!   records/docs through `RetrievalSource` (one counted call per lookup
//!   for cost twins). No second retrieval vocabulary, no snapshot cache,
//!   no hidden `collect` with model/cache side effects in any source.
//! - Engine wiring reuses `CodannaProjection`/`CodannaRank` (every route;
//!   ordering twins native), doctrine-replaying pass-through grounding
//!   (the leg-measured abstention verdict rides the bundle; serving
//!   never withholds rows on it but substantiation vetoes narration —
//!   see the wiring note), `CodannaDocsAdmission` plus post-judgment
//!   `CodannaDocsArbitrationPolicy`, native-precedence
//!   `CodannaSubstantiationPolicy`, and legacy-wording
//!   `CodannaFallbackBodyPolicy` over the request context, plus the
//!   governed judgment/choice/chat bridges and bounded rescue.
//! - Rendering maps `GroundedAnswer` plus the request-presentation context
//!   (`RequestContext`, populated by planner + retrieval) through the one
//!   answer projection; no policy is recomputed in the renderer. Known
//!   intentional divergences (hashed follow-up terms, never raw model
//!   terms) ride the documented gap codec rather than being hidden.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use fluent_grounding::grounded::{
    EvidenceSource, GroundedConfig, GroundedEngine, LookupRequest, Query, SourceBatch, SourceError,
    SourceFuture,
};

use crate::cli::commands::explain::retrieval::RetrievalBundle;
use crate::grounding_adapter::context::RequestContext;

/// Maximum new rescue lookups in the single bounded round, mirroring the
/// native follow-up term cap.
pub const MAX_RESCUE_NEW: usize = 4;

/// Single cohesive retrieval provider per query.
///
/// Built once per query from the shared retrieval bundle; the first
/// planned lookup serves the shared candidates once (records, docs, and
/// pool-level gaps), later lookups serve empty batches. Every lookup
/// still counts one call for cost twins. Read-only, local: no judge,
/// interpret, rescue, rank, trim, dials, or writes. Serving once keeps
/// the engine's identity merge from accounting the fan-out as
/// duplicates; post-judgment docs clearing runs in the engine via the
/// arbitration policy, never here.
pub struct RetrievalSource {
    name: String,
    bundle: Arc<RetrievalBundle>,
    calls: Arc<AtomicUsize>,
}

impl RetrievalSource {
    /// Build one provider for one planned lookup over the shared bundle.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        bundle: Arc<RetrievalBundle>,
        calls: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            name: name.into(),
            bundle,
            calls,
        }
    }
}

impl EvidenceSource for RetrievalSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn lookup(&self, _request: LookupRequest) -> SourceFuture<'_> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        // One shared retrieval served once: the first planned lookup
        // carries the candidates; repeating them per lookup would let
        // the engine's identity merge account the fan-out as duplicate
        // rows. Content is identical either way, so the claim winner
        // cannot change the answer.
        if self.bundle.served_claimed.swap(true, Ordering::SeqCst) {
            return Box::pin(async move {
                Ok(SourceBatch {
                    records: Vec::new(),
                    docs: Vec::new(),
                    gaps: Vec::new(),
                })
            });
        }
        let records = self
            .bundle
            .rows
            .iter()
            .map(|(item, _)| crate::grounding_adapter::source::to_generic_record(item))
            .collect::<Vec<_>>();
        let docs = self
            .bundle
            .docs
            .iter()
            .map(crate::grounding_adapter::source::to_generic_doc)
            .collect::<Vec<_>>();
        let gaps = self
            .bundle
            .gaps
            .iter()
            .chain(self.bundle.doc_gaps.iter())
            .map(crate::grounding_adapter::source::to_generic_gap)
            .collect::<Vec<_>>();
        Box::pin(async move {
            Ok(SourceBatch {
                records,
                docs,
                gaps,
            })
        })
    }
}

/// Rescue recall provider: one bounded rescue round over follow-up terms.
///
/// Runs at lookup time (terms arrive per round, so no prebuilt bundle):
/// path terms list file members, anything else recalls over the joined
/// terms — the native `rescue_recall` shape. Read-only, no judgment,
/// no persistence; the round is bounded once by the engine.
pub struct RescueRecallSource {
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    limit: usize,
    calls: Arc<AtomicUsize>,
}

impl RescueRecallSource {
    /// Build the rescue provider over the serving index and settings.
    #[must_use]
    pub fn new(
        facade: Arc<crate::indexing::IndexFacade>,
        settings: Arc<crate::config::Settings>,
        limit: usize,
        calls: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            facade,
            settings,
            limit: limit.max(1),
            calls,
        }
    }
}

impl EvidenceSource for RescueRecallSource {
    fn name(&self) -> &str {
        "rescue-recall"
    }

    fn lookup(&self, request: LookupRequest) -> SourceFuture<'_> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let facade = Arc::clone(&self.facade);
        let settings = Arc::clone(&self.settings);
        let limit = self.limit;
        let terms: Vec<String> = request
            .params
            .get("term")
            .and_then(|value| value.as_str())
            .map(|term| vec![term.to_string()])
            .unwrap_or_default();
        Box::pin(async move {
            if terms.is_empty() {
                return Ok(SourceBatch {
                    records: Vec::new(),
                    docs: Vec::new(),
                    gaps: Vec::new(),
                });
            }
            let excerpt_cap = settings.models.decision.max_excerpt_chars.max(1);
            let mut evidence =
                crate::cli::commands::explain::evidence::new_evidence(&request.query);
            // Native rescue shape: path terms list the file, everything
            // else recalls over the joined follow-up terms.
            if let Some(path) = terms.iter().find(|term| crate::query::is_path_query(term)) {
                crate::cli::commands::explain::evidence::collect_file(
                    &facade,
                    &settings,
                    path,
                    limit,
                    excerpt_cap,
                    &mut evidence,
                );
            } else {
                crate::cli::commands::explain::evidence::collect_recall(
                    &facade,
                    &terms.join(" "),
                    limit,
                    excerpt_cap,
                    &settings,
                    &mut evidence,
                );
            }
            Ok(SourceBatch {
                records: evidence
                    .items
                    .iter()
                    .map(crate::grounding_adapter::source::to_generic_record)
                    .collect(),
                docs: Vec::new(),
                gaps: evidence
                    .gaps
                    .iter()
                    .map(crate::grounding_adapter::source::to_generic_gap)
                    .collect(),
            })
        })
    }
}

/// Composite bounded acquisition source: performs one native shared
/// retrieval through the caller-owned blocking admission and returns the
/// resulting generic batch. The bundle is stored once for the request
/// context/policy projection; the engine consumes the prepared token.
pub struct CodannaRetrievalSource {
    service: Arc<crate::cli::commands::explain::ExplainService>,
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    intent: crate::query::Intent,
    query: String,
    limit: usize,
    calls: Arc<AtomicUsize>,
    bundle_slot: Arc<std::sync::Mutex<Option<Arc<RetrievalBundle>>>>,
}

impl CodannaRetrievalSource {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        service: Arc<crate::cli::commands::explain::ExplainService>,
        facade: Arc<crate::indexing::IndexFacade>,
        settings: Arc<crate::config::Settings>,
        intent: crate::query::Intent,
        query: String,
        limit: usize,
        calls: Arc<AtomicUsize>,
        bundle_slot: Arc<std::sync::Mutex<Option<Arc<RetrievalBundle>>>>,
    ) -> Self {
        Self {
            service,
            facade,
            settings,
            intent,
            query,
            limit,
            calls,
            bundle_slot,
        }
    }

    /// The bundle acquired once for this request, when available.
    #[must_use]
    pub fn bundle(&self) -> Option<Arc<RetrievalBundle>> {
        common_core::sync::lock(&self.bundle_slot).clone()
    }

    fn lookup_impl(
        &self,
        request: LookupRequest,
        control: fluent_grounding::grounded::LookupControl,
    ) -> SourceFuture<'_> {
        let service = Arc::clone(&self.service);
        let facade = Arc::clone(&self.facade);
        let settings = Arc::clone(&self.settings);
        let intent = self.intent;
        let query = self.query.clone();
        let limit = self.limit;
        let calls = Arc::clone(&self.calls);
        let bundle_slot = Arc::clone(&self.bundle_slot);
        let _ = request;
        Box::pin(async move {
            if control.abort.is_cancelled() {
                return Err(SourceError::Unavailable("lookup cancelled".to_string()));
            }
            calls.fetch_add(1, Ordering::SeqCst);
            let remaining = control
                .deadline
                .map(|deadline| deadline.saturating_duration_since(std::time::Instant::now()));
            let work = move || {
                let bundle = crate::cli::commands::explain::retrieval::retrieve_candidates(
                    &facade, &settings, intent, &query, limit,
                );
                let batch = bundle_to_source_batch(&bundle);
                *common_core::sync::lock(&bundle_slot) = Some(Arc::new(bundle));
                batch
            };
            let joined = async move {
                let result = if let Some(remaining) = remaining {
                    tokio::time::timeout(remaining, service.run_blocking(work)).await
                } else {
                    Ok(service.run_blocking(work).await)
                };
                match result {
                    Ok(Ok(batch)) => Ok(batch),
                    Ok(Err(error)) => Err(SourceError::Unavailable(format!(
                        "retrieval blocking task failed: {error}"
                    ))),
                    Err(_) => Err(SourceError::Unavailable("lookup timed out".to_string())),
                }
            };
            tokio::select! {
                biased;
                () = control.abort.cancelled() => Err(SourceError::Unavailable(
                    "lookup cancelled".to_string(),
                )),
                result = joined => result,
            }
        })
    }
}

impl EvidenceSource for CodannaRetrievalSource {
    fn name(&self) -> &str {
        crate::grounding_adapter::planner::RETRIEVAL_LOOKUP
    }

    fn lookup(&self, request: LookupRequest) -> SourceFuture<'_> {
        let control = fluent_grounding::grounded::LookupControl {
            abort: fluent_concurrency::stream::StreamAbort::new(),
            deadline: None,
            max_response_bytes: request.max_bytes,
            max_gap_bytes: usize::MAX,
            max_payload_bytes: usize::MAX,
        };
        self.lookup_impl(request, control)
    }

    fn lookup_with(
        &self,
        request: LookupRequest,
        control: fluent_grounding::grounded::LookupControl,
    ) -> SourceFuture<'_> {
        self.lookup_impl(request, control)
    }

    fn capabilities(&self) -> fluent_grounding::grounded::SourceCapabilities {
        fluent_grounding::grounded::SourceCapabilities {
            honors_abort: true,
            honors_deadline: true,
            enforces_response_bytes: false,
            enforces_gap_bytes: false,
            enforces_payload_bytes: false,
        }
    }
}

fn bundle_to_source_batch(bundle: &RetrievalBundle) -> SourceBatch {
    let records = bundle
        .rows
        .iter()
        .map(|(item, _)| crate::grounding_adapter::source::to_generic_record(item))
        .collect();
    let docs = bundle
        .docs
        .iter()
        .map(crate::grounding_adapter::source::to_generic_doc)
        .collect();
    let gaps = bundle
        .gaps
        .iter()
        .chain(bundle.doc_gaps.iter())
        .map(crate::grounding_adapter::source::to_generic_gap)
        .collect();
    SourceBatch {
        records,
        docs,
        gaps,
    }
}

/// Codanna domain adapter: supplies the generic engine with Codanna
/// planner/projection/rank/policies, the shared-retrieval sources, and
/// the optional model legs for one query. The builder's `adapter`
/// wiring fills absent policies from here; every decision remains a
/// Codanna-owned policy over the generic seams.
struct CodannaDomainAdapter {
    sources: Vec<(String, Arc<dyn EvidenceSource>)>,
    terms: Vec<String>,
    refiner: Arc<dyn fluent_grounding::grounded::EvidenceRefiner>,
    enricher: Arc<dyn fluent_grounding::grounded::EvidenceEnricher>,
    fallback: Arc<dyn fluent_grounding::grounded::FallbackBodyPolicy>,
    judgment: Option<Arc<dyn fluent_grounding::grounded::JudgmentStage>>,
    choice: Option<Arc<dyn fluent_grounding::grounded::ChoiceStage>>,
    chat: Option<Arc<dyn fluent_grounding::grounded::GovernedChatStage>>,
    rerank_gate: Option<Arc<dyn fluent_grounding::grounded::RerankGate>>,
    rescue: Option<fluent_grounding::grounded::RescueConfig>,
    rescue_context: Option<Arc<dyn fluent_grounding::grounded::RescueContext>>,
    post_rescue_judgment: bool,
    doctrine_abstained: bool,
    doctrine_reasons: Vec<String>,
}

impl fluent_grounding::grounded::DomainAdapter for CodannaDomainAdapter {
    fn sources(&self) -> Vec<(String, Arc<dyn EvidenceSource>)> {
        self.sources.clone()
    }

    fn planner(&self) -> Option<Arc<dyn fluent_grounding::grounded::Planner>> {
        Some(
            Arc::new(crate::grounding_adapter::planner::CodannaPlanner::new())
                as Arc<dyn fluent_grounding::grounded::Planner>,
        )
    }

    fn projection(&self) -> Option<Arc<dyn fluent_grounding::grounded::RecordProjection>> {
        Some(
            Arc::new(crate::grounding_adapter::projection::CodannaProjection)
                as Arc<dyn fluent_grounding::grounded::RecordProjection>,
        )
    }

    fn rank_policy(&self) -> Option<Arc<dyn fluent_grounding::grounded::RankPolicy>> {
        Some(Arc::new(crate::grounding_adapter::rank::CodannaRank)
            as Arc<dyn fluent_grounding::grounded::RankPolicy>)
    }

    fn grounding_policy(&self) -> Option<Arc<dyn fluent_grounding::grounded::GroundingPolicy>> {
        // Serving parity: the abstention verdict is leg-owned in native
        // serving (measured inside recall legs; serving never withholds
        // rows on it, but substantiation vetoes narration on it). The
        // shared bundle carries that leg verdict, so the serving policy
        // replays it verbatim — never re-measuring over the served set
        // (which drifted: spurious abstentions on pools the legs had
        // already judged) and never dropping the veto (which let
        // synthesis dial on pools native withheld). The measuring
        // policy stays for calibration/unit paths.
        Some(Arc::new(
            crate::grounding_adapter::grounding::CodannaGroundingPolicy::pass_through_with_doctrine(
                self.doctrine_abstained,
                self.doctrine_reasons.clone(),
            ),
        )
            as Arc<dyn fluent_grounding::grounded::GroundingPolicy>)
    }

    fn docs_admission(&self) -> Option<Arc<dyn fluent_grounding::grounded::DocsAdmissionPolicy>> {
        Some(
            Arc::new(crate::grounding_adapter::docs::CodannaDocsAdmission::new(
                self.terms.clone(),
            )) as Arc<dyn fluent_grounding::grounded::DocsAdmissionPolicy>,
        )
    }

    fn docs_arbitration(
        &self,
    ) -> Option<Arc<dyn fluent_grounding::grounded::DocsArbitrationPolicy>> {
        Some(
            Arc::new(crate::grounding_adapter::docs_arbitration::CodannaDocsArbitrationPolicy)
                as Arc<dyn fluent_grounding::grounded::DocsArbitrationPolicy>,
        )
    }

    fn refiner(&self) -> Option<Arc<dyn fluent_grounding::grounded::EvidenceRefiner>> {
        Some(Arc::clone(&self.refiner))
    }

    fn enricher(&self) -> Option<Arc<dyn fluent_grounding::grounded::EvidenceEnricher>> {
        Some(Arc::clone(&self.enricher))
    }

    fn substantiation(&self) -> Option<Arc<dyn fluent_grounding::grounded::SubstantiationPolicy>> {
        Some(
            Arc::new(crate::grounding_adapter::substantiation::CodannaSubstantiationPolicy)
                as Arc<dyn fluent_grounding::grounded::SubstantiationPolicy>,
        )
    }

    fn fallback_body(&self) -> Option<Arc<dyn fluent_grounding::grounded::FallbackBodyPolicy>> {
        Some(Arc::clone(&self.fallback))
    }

    fn judgment(&self) -> Option<Arc<dyn fluent_grounding::grounded::JudgmentStage>> {
        self.judgment.clone()
    }

    fn choice(&self) -> Option<Arc<dyn fluent_grounding::grounded::ChoiceStage>> {
        self.choice.clone()
    }

    fn chat(&self) -> Option<Arc<dyn fluent_grounding::grounded::GovernedChatStage>> {
        self.chat.clone()
    }

    fn rerank_gate(&self) -> Option<Arc<dyn fluent_grounding::grounded::RerankGate>> {
        self.rerank_gate.clone()
    }

    fn rescue(&self) -> Option<fluent_grounding::grounded::RescueConfig> {
        self.rescue.clone()
    }

    fn rescue_context(&self) -> Option<Arc<dyn fluent_grounding::grounded::RescueContext>> {
        self.rescue_context.clone()
    }

    fn post_rescue_judgment(&self) -> bool {
        self.post_rescue_judgment
    }
}

/// Full live answer exclusively through the generic engine.
///
/// Flow: vector gate (same as native) → one shared retrieval → request
/// context → generic engine (plan/rank/grounding/arbitration/
/// substantiation/fallback + optional judgment/chat) → answer projection
/// twins. `allow_model=false` + `no_chat` + no stages gives a
/// deterministic zero-dial live test; enabling stages adds governed dials.
#[allow(clippy::too_many_arguments)]
pub async fn answer_live_generic(
    query: &str,
    intent: crate::query::Intent,
    planned: &crate::cli::commands::explain::plan::ExplainPlan,
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    limit: usize,
    no_chat: bool,
    with_judgment: bool,
    with_chat: bool,
) -> Result<
    (
        crate::cli::commands::explain::render::Answer,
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
        no_chat,
        with_judgment,
        with_chat,
        Arc::new(crate::cli::commands::explain::ExplainService::default()),
    )
    .await
}

/// Full live answer through a caller-owned shared explain service.
#[allow(clippy::too_many_arguments)]
pub async fn answer_live_generic_with_service(
    query: &str,
    intent: crate::query::Intent,
    planned: &crate::cli::commands::explain::plan::ExplainPlan,
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    limit: usize,
    no_chat: bool,
    with_judgment: bool,
    with_chat: bool,
    service: Arc<crate::cli::commands::explain::ExplainService>,
) -> Result<
    (
        crate::cli::commands::explain::render::Answer,
        fluent_grounding::grounded::GroundedAnswer,
        usize,
        u128,
    ),
    String,
> {
    let terms = planned.subject.clone();
    let mut config = GroundedConfig::default();
    config.max_records = limit.clamp(
        1,
        crate::cli::commands::explain::evidence::EXPLAIN_MAX_ITEMS,
    );
    let generic_query = Query::new(query.to_string()).with_terms(terms.clone());
    let generic_plan = <crate::grounding_adapter::planner::CodannaPlanner as fluent_grounding::grounded::Planner>::plan(
        &crate::grounding_adapter::planner::CodannaPlanner::new(),
        &generic_query,
    )
    .map_err(|error| error.to_string())?;
    let started = std::time::Instant::now();
    let abort = fluent_concurrency::stream::StreamAbort::new();
    let deadline =
        std::time::Instant::now() + std::time::Duration::from_millis(config.answer_timeout_ms);
    let calls = Arc::new(AtomicUsize::new(0));
    let bundle_slot = Arc::new(std::sync::Mutex::new(None));
    let retrieval_source = Arc::new(CodannaRetrievalSource::new(
        Arc::clone(&service),
        Arc::clone(&facade),
        Arc::clone(&settings),
        intent,
        query.to_string(),
        limit,
        Arc::clone(&calls),
        bundle_slot,
    ));
    let lookup_control = fluent_grounding::grounded::LookupControl {
        abort: abort.clone(),
        deadline: Some(deadline),
        max_response_bytes: config.max_response_bytes,
        max_gap_bytes: usize::MAX,
        max_payload_bytes: config.max_payload_bytes,
    };
    let prepared = fluent_grounding::grounded::prepare_evidence(
        &generic_plan,
        crate::grounding_adapter::planner::RETRIEVAL_LOOKUP,
        Arc::clone(&retrieval_source) as Arc<dyn EvidenceSource>,
        fluent_grounding::grounded::EvidenceLimits::from_config(&config, None),
        lookup_control,
    )
    .await
    .map_err(|error| error.to_string())?;
    let bundle = retrieval_source
        .bundle()
        .ok_or_else(|| "retrieval produced no bundle".to_string())?;
    let context = RequestContext::from_plan_and_bundle(planned, &bundle, &settings, no_chat);
    // Model legs mirror the native gates: judgment and choice run only
    // when the caller enables them (`with_judgment`) and the pool would be
    // judged natively.
    let judgeable = with_judgment
        && bundle.facts.scope != "file"
        && bundle.card_text.is_none()
        && bundle.facts.card_text.is_none()
        && intent != crate::query::Intent::Orientation
        && !bundle.head_complete;
    let judgment_stage = if judgeable {
        crate::grounding_adapter::decision::codanna_judgment_stage(&settings)
    } else {
        None
    };
    let choiceable = judgeable
        && (bundle.facts.recall_rung.is_some() || bundle.facts.list_only)
        && bundle.rows.len() > 1;
    let choice_stage = if choiceable {
        crate::grounding_adapter::decision::codanna_choice_stage(&settings, bundle.facts.list_only)
    } else {
        None
    };
    let (chat_stage, rerank_gate) = if with_chat {
        let stage = live_chat_stage_with_card(
            &settings,
            no_chat,
            query,
            &planned.intent,
            &context.scope,
            &context.domain,
            context.list_only,
            &context.card_files,
            context.card_text.is_some(),
        );
        let gate = Arc::new(crate::grounding_adapter::chat::CodannaRerankGate::new(
            no_chat,
            context.recall_rung.clone(),
            context.list_only,
        )) as Arc<dyn fluent_grounding::grounded::RerankGate>;
        (stage, Some(gate))
    } else {
        (None, None)
    };
    let chat_usable = crate::cli::commands::explain::synthesize::chat_usable(&settings);
    let rescue_enabled =
        with_judgment && !no_chat && with_chat && chat_usable && !bundle.head_complete;
    let mut sources: Vec<(String, Arc<dyn EvidenceSource>)> = vec![(
        crate::grounding_adapter::planner::RETRIEVAL_LOOKUP.to_string(),
        Arc::clone(&retrieval_source) as Arc<dyn EvidenceSource>,
    )];
    let (rescue, rescue_context, post_rescue_judgment) = if rescue_enabled {
        sources.push((
            "rescue-recall".to_string(),
            Arc::new(RescueRecallSource::new(
                Arc::clone(&facade),
                Arc::clone(&settings),
                limit,
                Arc::clone(&calls),
            )) as Arc<dyn EvidenceSource>,
        ));
        (
            Some(fluent_grounding::grounded::RescueConfig::new(
                Arc::new(crate::grounding_adapter::rescue::CodannaRescueTrigger),
                Arc::new(crate::grounding_adapter::rescue::CodannaRescueMapper),
                MAX_RESCUE_NEW,
            )),
            Some(
                Arc::new(crate::grounding_adapter::rescue::CodannaRescueContext)
                    as Arc<dyn fluent_grounding::grounded::RescueContext>,
            ),
            true,
        )
    } else {
        (None, None, false)
    };
    let refiner_terms = crate::cli::commands::explain::evidence::order_terms(query);
    let refiner_impl = Arc::new(
        crate::grounding_adapter::refine::CodannaRefiner::new(
            Arc::clone(&facade),
            Arc::clone(&settings),
            refiner_terms,
            bundle.facts.scope != "file" && !bundle.facts.list_only,
        )
        .with_service(Arc::clone(&service)),
    );
    let adapter = CodannaDomainAdapter {
        sources,
        terms: terms.clone(),
        refiner: Arc::clone(&refiner_impl) as Arc<dyn fluent_grounding::grounded::EvidenceRefiner>,
        enricher: refiner_impl as Arc<dyn fluent_grounding::grounded::EvidenceEnricher>,
        fallback: Arc::new(
            crate::grounding_adapter::answer::CodannaFallbackBodyPolicy::from_context(&context),
        ) as Arc<dyn fluent_grounding::grounded::FallbackBodyPolicy>,
        judgment: judgment_stage,
        choice: choice_stage,
        chat: chat_stage,
        rerank_gate,
        rescue,
        rescue_context,
        post_rescue_judgment,
        doctrine_abstained: bundle.facts.doctrine_abstained,
        doctrine_reasons: bundle.facts.doctrine_reasons.clone(),
    };
    let engine = GroundedEngine::builder()
        .adapter(Arc::new(adapter) as Arc<dyn fluent_grounding::grounded::DomainAdapter>)
        .consistent_round(true)
        .config(config)
        .build()
        .map_err(|error| error.to_string())?;
    let generic = engine
        .answer_with_prepared(
            generic_query,
            fluent_grounding::grounded::AnswerControls::new()
                .with_abort(abort)
                .with_deadline(deadline),
            prepared,
        )
        .await
        .map_err(|error| error.to_string())?;
    let latency_ms = started.elapsed().as_millis();
    let calls_n = calls.load(Ordering::SeqCst);
    let native = crate::grounding_adapter::answer::map_answer(&generic, &context, planned);
    Ok((native, generic, calls_n, latency_ms))
}

/// Live chat stage over the real chat transport, if usable and allowed.
///
/// Returns `None` when `no_chat`, when no `[models.chat]` endpoint is
/// configured, or when transport construction fails (zero dials).
/// Otherwise builds the production governed stage: native prompt wording
/// through the shared projection, transport constructed exactly like the
/// decision crate's chat client constructor (endpoint validation, timeouts,
/// redaction-before-cap, retry-once on timeouts), and the existing
/// serving budgets. Single-message envelope is the documented generic
/// normalization; wording matches serving bytes.
#[must_use]
pub fn live_chat_stage(
    settings: &crate::config::Settings,
    no_chat: bool,
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
    list_only: bool,
    card_files: &[String],
) -> Option<Arc<dyn fluent_grounding::grounded::GovernedChatStage>> {
    live_chat_stage_with_card(
        settings,
        no_chat,
        query,
        intent_label,
        scope,
        domain,
        list_only,
        card_files,
        false,
    )
}

/// Live chat stage with explicit card presence for presentation filtering.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn live_chat_stage_with_card(
    settings: &crate::config::Settings,
    no_chat: bool,
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
    list_only: bool,
    card_files: &[String],
    card_present: bool,
) -> Option<Arc<dyn fluent_grounding::grounded::GovernedChatStage>> {
    if no_chat {
        return None;
    }
    let record = &settings.models.chat;
    if !record.enabled || record.base_url.trim().is_empty() {
        return None;
    }
    // Same construction as the decision crate's chat client constructor:
    // validated endpoint, configured timeout, redaction and retry owned
    // by the governed send.
    common_core::http::ensure_tls_provider();
    if crate::config::models::check_endpoint_base_url(&record.base_url).is_err() {
        return None;
    }
    let timeout = std::time::Duration::from_millis(record.timeout_ms.max(1));
    let config = fluent_llm::LlmConfig::new()
        .api_url(record.base_url.clone())
        .model(record.model.clone())
        .timeout(timeout)
        .build();
    let transport =
        fluent_llm::chat_transport::ChatTransport::with_config(config).with_allow_remote(true);
    let projection = Arc::new(
        crate::grounding_adapter::prompts::CodannaPromptProjection::new(
            query.to_string(),
            intent_label.to_string(),
            scope.to_string(),
            domain.to_string(),
        ),
    );
    let stage = crate::grounding_adapter::chat::CodannaGovernedChatStage::new(
        transport,
        projection,
        crate::cli::commands::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
        crate::cli::commands::explain::synthesize::EXPLAIN_DOC_BUDGET_CHARS,
    )
    .ok()?
    .with_list_only(list_only)
    .with_card_files(card_files.to_vec())
    .with_card_present(card_present);
    Some(Arc::new(stage) as Arc<dyn fluent_grounding::grounded::GovernedChatStage>)
}
