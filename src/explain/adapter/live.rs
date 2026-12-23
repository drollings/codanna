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

use crate::explain::adapter::context::RequestContext;
use crate::explain::retrieval::RetrievalBundle;

/// Maximum new rescue lookups in the single bounded round, mirroring the
/// native follow-up term cap.
pub const MAX_RESCUE_NEW: usize = 4;
type RankedCandidates = Arc<
    std::sync::Mutex<std::collections::HashMap<String, crate::explain::investigation::Candidate>>,
>;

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
            .map(|(item, _)| crate::explain::adapter::source::to_generic_record(item))
            .collect::<Vec<_>>();
        let docs = self
            .bundle
            .docs
            .iter()
            .map(crate::explain::adapter::source::to_generic_doc)
            .collect::<Vec<_>>();
        let gaps = self
            .bundle
            .gaps
            .iter()
            .chain(self.bundle.doc_gaps.iter())
            .map(crate::explain::adapter::source::to_generic_gap)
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
    service: Arc<crate::explain::ExplainService>,
    candidates: RankedCandidates,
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
            service: Arc::new(crate::explain::ExplainService::default()),
            candidates: RankedCandidates::default(),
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
        let service = Arc::clone(&self.service);
        let candidates = Arc::clone(&self.candidates);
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
            service
                .run_blocking(move || {
                    let query = terms.join(" ");
                    let intent = crate::query::classify(&query).intent;
                    let excerpt_cap = settings.models.decision.max_excerpt_chars.max(1);
                    let mut evidence = crate::explain::evidence::new_evidence(&request.query);
                    let mut omitted_symbols = Vec::new();
                    if matches!(
                        intent,
                        crate::query::Intent::Exact
                            | crate::query::Intent::Definition
                            | crate::query::Intent::CallerSeeking
                    ) {
                        crate::explain::evidence::collect_resolved(
                            &facade,
                            &settings,
                            &query,
                            intent,
                            limit,
                            excerpt_cap,
                            &mut evidence,
                            &mut omitted_symbols,
                        );
                    } else {
                        crate::explain::evidence::collect_recall(
                            &facade,
                            &query,
                            limit,
                            excerpt_cap,
                            &settings,
                            &mut evidence,
                        );
                    }
                    remember_candidates(&candidates, evidence.items.iter());
                    SourceBatch {
                        records: evidence
                            .items
                            .iter()
                            .map(crate::explain::adapter::source::to_generic_record)
                            .collect(),
                        docs: Vec::new(),
                        gaps: evidence
                            .gaps
                            .iter()
                            .map(crate::explain::adapter::source::to_generic_gap)
                            .collect(),
                    }
                })
                .await
                .map_err(|error| SourceError::Unavailable(format!("rescue lookup failed: {error}")))
        })
    }
}

fn remember_candidates<'a>(
    ledger: &RankedCandidates,
    items: impl Iterator<Item = &'a crate::explain::evidence::EvidenceItem>,
) {
    let mut ledger = common_core::sync::lock(ledger);
    for item in items {
        let evidence_id = super::source::canonical_evidence_id(&item.file, item.symbol_id);
        ledger.entry(evidence_id.clone()).or_insert_with(|| {
            crate::explain::investigation::Candidate {
                evidence_id,
                citation: format!("{} :: {}", item.file, item.symbol),
                symbol_id: item.symbol_id,
                kind: item.kind.clone(),
                freshness: item.freshness.as_str(),
                phase: "rank-trim",
                reason: "serving-limit",
            }
        });
    }
}

/// Composite bounded acquisition source: performs one native shared
/// retrieval through the caller-owned blocking admission and returns the
/// resulting generic batch. The bundle is stored once for the request
/// context/policy projection; the engine consumes the prepared token.
pub struct CodannaRetrievalSource {
    service: Arc<crate::explain::ExplainService>,
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    intent: crate::query::Intent,
    query: String,
    limit: usize,
    calls: Arc<AtomicUsize>,
    bundle_slot: Arc<std::sync::Mutex<Option<Arc<RetrievalBundle>>>>,
    loop_config: crate::explain::drill::ExplainLoopConfig,
}

impl CodannaRetrievalSource {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        service: Arc<crate::explain::ExplainService>,
        facade: Arc<crate::indexing::IndexFacade>,
        settings: Arc<crate::config::Settings>,
        intent: crate::query::Intent,
        query: String,
        limit: usize,
        calls: Arc<AtomicUsize>,
        bundle_slot: Arc<std::sync::Mutex<Option<Arc<RetrievalBundle>>>>,
        loop_config: crate::explain::drill::ExplainLoopConfig,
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
            loop_config,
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
        let loop_config = self.loop_config;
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
                let mut bundle = crate::explain::retrieval::retrieve_candidates(
                    &facade, &settings, intent, &query, limit,
                );
                crate::explain::drill::augment_bundle(
                    &facade,
                    &settings,
                    &query,
                    intent,
                    &mut bundle,
                    loop_config,
                );
                let mut batch = bundle_to_source_batch(&bundle);
                // Grounded-row count shared by both supplements below:
                // recall can serve ungrounded lead rows, which are not
                // code answers. Coverage is the deterministic measure.
                let grounded_rows = {
                    let grounding_terms = crate::explain::evidence::order_terms(&query);
                    bundle
                        .rows
                        .iter()
                        .filter(|(item, _)| {
                            crate::explain::evidence::coverage_of(item, &grounding_terms) > 0
                        })
                        .count()
                };
                // Empty-pool supplement: configured document collections
                // serve verified sections only when neither grounded code
                // rows nor live docs answered, so healthy code routes
                // keep their bytes and docs precedence rules downstream.
                // Read-only: the collection source opens a store only.
                if grounded_rows == 0
                    && bundle.docs.is_empty()
                    && crate::explain::evidence::wants_docs(intent)
                    && settings.documents.enabled
                    && !settings.documents.collections.is_empty()
                {
                    let terms = crate::explain::docs::required_terms(&query);
                    let source =
                        crate::explain::adapter::document_source::DocumentCollectionSource::new(
                            Arc::clone(&settings),
                        );
                    let (sections, gaps) = source.collect(&query, &terms, limit);
                    for section in &sections {
                        let doc = crate::explain::adapter::source::to_generic_doc(section);
                        if !batch.docs.iter().any(|existing| existing.id == doc.id) {
                            batch.docs.push(doc);
                        }
                    }
                    batch.gaps.extend(
                        gaps.iter()
                            .map(crate::explain::adapter::source::to_generic_gap),
                    );
                }
                // Purpose supplement: deterministic sufficiency requires
                // no grounded code row; purpose docs then answer through
                // the same admission/arbitration rules as live docs.
                // Freshness and gaps ride each record; no model vote.
                if crate::explain::adapter::purpose_source::should_supplement(
                    grounded_rows,
                    crate::explain::evidence::wants_docs(intent),
                ) {
                    let terms = crate::explain::docs::required_terms(&query);
                    let workspace = crate::query::workspace_dir(settings.workspace_root.as_deref());
                    let source =
                        crate::explain::adapter::purpose_source::PurposeMetadataSource::new(
                            Arc::clone(facade.document_index()),
                            workspace,
                        );
                    let (docs, gaps) = source.collect(&terms, limit);
                    for doc in docs {
                        if !batch.docs.iter().any(|existing| existing.id == doc.id) {
                            batch.docs.push(doc);
                        }
                    }
                    batch.gaps.extend(
                        gaps.iter()
                            .map(crate::explain::adapter::source::to_generic_gap),
                    );
                }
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
        crate::explain::adapter::planner::RETRIEVAL_LOOKUP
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
        .map(|(item, _)| crate::explain::adapter::source::to_generic_record(item))
        .collect();
    let docs = bundle
        .docs
        .iter()
        .map(crate::explain::adapter::source::to_generic_doc)
        .collect();
    let gaps = bundle
        .gaps
        .iter()
        .chain(bundle.doc_gaps.iter())
        .map(crate::explain::adapter::source::to_generic_gap)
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
#[derive(Clone)]
struct CodannaDomainAdapter {
    rank: Arc<crate::explain::adapter::rank::InvestigationRank>,
    sources: Vec<(String, Arc<dyn EvidenceSource>)>,
    terms: Vec<String>,
    document_path: bool,
    refiner: Option<Arc<dyn fluent_grounding::grounded::EvidenceRefiner>>,
    enricher: Option<Arc<dyn fluent_grounding::grounded::EvidenceEnricher>>,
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
    prose_gate: bool,
}

impl fluent_grounding::grounded::DomainAdapter for CodannaDomainAdapter {
    fn sources(&self) -> Vec<(String, Arc<dyn EvidenceSource>)> {
        self.sources.clone()
    }

    fn planner(&self) -> Option<Arc<dyn fluent_grounding::grounded::Planner>> {
        Some(
            Arc::new(crate::explain::adapter::planner::CodannaPlanner::new())
                as Arc<dyn fluent_grounding::grounded::Planner>,
        )
    }

    fn projection(&self) -> Option<Arc<dyn fluent_grounding::grounded::RecordProjection>> {
        Some(
            Arc::new(crate::explain::adapter::projection::CodannaProjection)
                as Arc<dyn fluent_grounding::grounded::RecordProjection>,
        )
    }

    fn rank_policy(&self) -> Option<Arc<dyn fluent_grounding::grounded::RankPolicy>> {
        Some(self.rank.clone())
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
            crate::explain::adapter::grounding::CodannaGroundingPolicy::pass_through_with_doctrine(
                self.doctrine_abstained,
                self.doctrine_reasons.clone(),
            ),
        )
            as Arc<dyn fluent_grounding::grounded::GroundingPolicy>)
    }

    fn docs_admission(&self) -> Option<Arc<dyn fluent_grounding::grounded::DocsAdmissionPolicy>> {
        Some(Arc::new(
            crate::explain::adapter::docs::CodannaDocsAdmission::new(self.terms.clone())
                .for_document_path(self.document_path),
        )
            as Arc<dyn fluent_grounding::grounded::DocsAdmissionPolicy>)
    }

    fn docs_arbitration(
        &self,
    ) -> Option<Arc<dyn fluent_grounding::grounded::DocsArbitrationPolicy>> {
        Some(
            Arc::new(crate::explain::adapter::docs_arbitration::CodannaDocsArbitrationPolicy)
                as Arc<dyn fluent_grounding::grounded::DocsArbitrationPolicy>,
        )
    }

    fn refiner(&self) -> Option<Arc<dyn fluent_grounding::grounded::EvidenceRefiner>> {
        self.refiner.clone()
    }

    fn enricher(&self) -> Option<Arc<dyn fluent_grounding::grounded::EvidenceEnricher>> {
        self.enricher.clone()
    }

    fn substantiation(&self) -> Option<Arc<dyn fluent_grounding::grounded::SubstantiationPolicy>> {
        Some(Arc::new(
            crate::explain::adapter::substantiation::VerifiedSubstantiation {
                prose_gate: self.prose_gate,
            },
        )
            as Arc<dyn fluent_grounding::grounded::SubstantiationPolicy>)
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
    planned: &crate::explain::plan::ExplainPlan,
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    limit: usize,
    no_chat: bool,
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
        no_chat,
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
    no_chat: bool,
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
    answer_live_generic_with_service_and_loop(
        query,
        intent,
        planned,
        facade,
        settings,
        limit,
        no_chat,
        with_judgment,
        with_chat,
        service,
        crate::explain::drill::ExplainLoopConfig::disabled(),
    )
    .await
}

/// Full live answer through a caller-owned shared explain service with the
/// bounded drill-down budget resolved for this request.
#[allow(clippy::too_many_arguments)]
pub async fn answer_live_generic_with_service_and_loop(
    query: &str,
    intent: crate::query::Intent,
    planned: &crate::explain::plan::ExplainPlan,
    facade: Arc<crate::indexing::IndexFacade>,
    settings: Arc<crate::config::Settings>,
    limit: usize,
    no_chat: bool,
    with_judgment: bool,
    with_chat: bool,
    service: Arc<crate::explain::ExplainService>,
    loop_config: crate::explain::drill::ExplainLoopConfig,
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
    let mut config = GroundedConfig::default();
    config.max_records = limit.clamp(1, crate::explain::evidence::EXPLAIN_MAX_ITEMS);
    // Preserve the lexical literal/stem and vector pools through ranking.
    // The generic engine still enforces its independent source byte ceiling.
    config.max_records_per_source = 3 * crate::explain::evidence::EXPLAIN_RECALL_DEPTH
        + crate::explain::evidence::EXPLAIN_GRAPH_ROWS
        + crate::explain::evidence::EXPLAIN_NAME_ROWS;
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
    let retrieval_source = Arc::new(CodannaRetrievalSource::new(
        Arc::clone(&service),
        Arc::clone(&facade),
        Arc::clone(&settings),
        intent,
        query.to_string(),
        limit,
        Arc::clone(&calls),
        bundle_slot,
        loop_config,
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
    let adjacency: std::collections::HashMap<u32, std::collections::HashSet<u32>> = bundle
        .investigation
        .targets
        .iter()
        .flat_map(|target| {
            target
                .neighbors
                .iter()
                .map(move |neighbor| (target.symbol_id, neighbor.symbol_id))
        })
        .fold(std::collections::HashMap::new(), |mut map, (from, to)| {
            map.entry(from).or_default().insert(to);
            map.entry(to).or_default().insert(from);
            map
        });
    let taxonomy = if settings.recall.domain_funnel {
        crate::taxonomy::Taxonomy::load(&settings.index_path).map(Arc::new)
    } else {
        None
    };
    let rank_context = Arc::new(
        crate::explain::rank::QueryRankContext::from_query_and_rows_with_taxonomy(
            &generic_plan.query,
            bundle.rows.iter().map(|(item, _)| item),
            &adjacency,
            taxonomy,
        ),
    );
    let context = RequestContext::from_plan_and_bundle(planned, &bundle, &settings, no_chat);
    let branch_context = crate::explain::docs::branch_context_summary(&context.doc_branches);
    let anchored = !bundle.investigation.targets.is_empty();
    let literal_lookup =
        crate::query::interpret_structure(query).operation == crate::query::Operation::Lookup;
    let analysis = super::analysis::AnalysisSlot::default();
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
    judge_settings.models.decision.timeout_ms =
        judge_settings.models.decision.timeout_ms.min(2_500);
    let judgment_stage = if judgeable {
        super::decision::judgment_stage_with_context(
            &judge_settings,
            Arc::clone(&service),
            Some(Arc::clone(&analysis)),
            Some(decision_hint.clone()),
            context.doc_branches.clone(),
        )
    } else {
        None
    };
    let choiceable = judgeable
        && (bundle.facts.recall_rung.is_some() || bundle.facts.list_only)
        && bundle.rows.len() > 1;
    let choice_stage = if choiceable {
        super::decision::choice_stage_with_context(
            &judge_settings,
            bundle.facts.list_only,
            Some(Arc::clone(&analysis)),
            Some(decision_hint),
            context.doc_branches.clone(),
            Arc::clone(&service),
        )
    } else {
        None
    };
    let (chat_stage, rerank_gate) = if with_chat
        && context.scope != "document"
        && (!anchored || matches!(intent, crate::query::Intent::Conceptual))
    {
        let stage = configured_chat_stage(
            &settings,
            no_chat,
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
        });
        // Keep the serving order deterministic until a calibration earns
        // model reranking. Choice still records a closed advisory vote.
        let gate = Arc::new(crate::explain::adapter::chat::CodannaRerankGate::new(
            true, None, false,
        )) as Arc<dyn fluent_grounding::grounded::RerankGate>;
        (stage, Some(gate))
    } else {
        (None, None)
    };
    let rescue_enabled = !anchored && chat_stage.is_some() && !bundle.head_complete;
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
            Some(Arc::new(super::rescue::InvestigationRescueContext(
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
            prefer_production: !terms.iter().any(|term| {
                matches!(
                    term.as_str(),
                    "test"
                        | "tests"
                        | "fixture"
                        | "fixtures"
                        | "example"
                        | "examples"
                        | "benchmark"
                        | "benchmarks"
                        | "generated"
                )
            }),
            context: Some(Arc::clone(&rank_context)),
            conceptual_demotion: settings.recall.conceptual_demotion,
            dominant_file_boost: settings.recall.dominant_file_boost,
            cluster_boost: settings.recall.cluster_boost,
            cluster_prefix: settings.recall.cluster_prefix,
            cluster_grounded: settings.recall.cluster_grounded,
            cluster_guarded: settings.recall.cluster_guarded,
            cluster_rwr: settings.recall.cluster_rwr,
            cluster_subject: settings.recall.cluster_subject,
            leg_agreement: settings.recall.leg_agreement,
            cluster_rwr2: settings.recall.cluster_rwr2,
            domain_funnel: settings.recall.domain_funnel,
            cluster_mid: settings.recall.cluster_mid,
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
        rerank_gate,
        rescue,
        rescue_context,
        post_rescue_judgment,
        doctrine_abstained: bundle.facts.doctrine_abstained,
        doctrine_reasons: bundle.facts.doctrine_reasons.clone(),
        prose_gate: settings.recall.prose_gate,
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
            adapter.rerank_gate = None;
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
            .map(|(item, _)| format!("{} :: {}", item.file, item.symbol))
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
        .consistent_round(true)
        .lookup_timeout_ms(Some(3_000))
        .config(config)
        .build()
        .map_err(|error| error.to_string())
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
    configured_chat_stage(
        settings,
        no_chat,
        query,
        intent_label,
        scope,
        domain,
        list_only,
        card_files,
        card_present,
        None,
    )
    .map(|stage| Arc::new(stage) as Arc<dyn fluent_grounding::grounded::GovernedChatStage>)
}

#[allow(clippy::too_many_arguments)]
fn configured_chat_stage(
    settings: &crate::config::Settings,
    no_chat: bool,
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
    list_only: bool,
    card_files: &[String],
    card_present: bool,
    branch_context: Option<&str>,
) -> Option<super::chat::CodannaGovernedChatStage> {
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
    // Honor the configured per-attempt budget; the whole-answer deadline
    // and abort token still bound the turn (including the shared
    // transport's single cold-start retry).
    let timeout = std::time::Duration::from_millis(record.timeout_ms.max(1));
    let config = fluent_llm::LlmConfig::new()
        .api_url(record.base_url.clone())
        .model(record.model.clone())
        .timeout(timeout)
        .build();
    let transport =
        fluent_llm::chat_transport::ChatTransport::with_config(config).with_allow_remote(true);
    let mut projection = crate::explain::adapter::prompts::CodannaPromptProjection::new(
        query.to_string(),
        intent_label.to_string(),
        scope.to_string(),
        domain.to_string(),
    );
    if let Some(branch) = branch_context {
        projection = projection.with_branch_context(branch);
    }
    let projection = Arc::new(projection);
    let stage = crate::explain::adapter::chat::CodannaGovernedChatStage::new(
        transport,
        projection,
        crate::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
        crate::explain::synthesize::EXPLAIN_DOC_BUDGET_CHARS,
    )
    .ok()?
    .with_list_only(list_only)
    .with_card_files(card_files.to_vec())
    .with_card_present(card_present);
    Some(stage)
}
