//! Retrieval/source providers and request rank context for the live adapter.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use fluent_grounding::grounded::{
    EvidenceSource, LookupRequest, SourceBatch, SourceError, SourceFuture,
};

use crate::explain::retrieval::RetrievalBundle;

/// Maximum new rescue lookups in the single bounded round, mirroring the
/// native follow-up term cap.
pub const MAX_RESCUE_NEW: usize = 4;
pub(super) type RankedCandidates = Arc<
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
    pub(super) facade: Arc<crate::indexing::IndexFacade>,
    pub(super) settings: Arc<crate::config::Settings>,
    pub(super) limit: usize,
    pub(super) calls: Arc<AtomicUsize>,
    pub(super) service: Arc<crate::explain::ExplainService>,
    pub(super) candidates: RankedCandidates,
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

pub(super) fn remember_candidates<'a>(
    ledger: &RankedCandidates,
    items: impl Iterator<Item = &'a crate::explain::evidence::EvidenceItem>,
) {
    let mut ledger = common_core::sync::lock(ledger);
    for item in items {
        let evidence_id =
            crate::explain::adapter::source::canonical_evidence_id(&item.file, item.symbol_id);
        ledger.entry(evidence_id.clone()).or_insert_with(|| {
            crate::explain::investigation::Candidate {
                evidence_id,
                citation: crate::query::citation_label(&item.file, &item.symbol),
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
                // Pure single retrieval through the shared owner.
                let bundle = crate::explain::retrieval::retrieve_candidates(
                    &facade, &settings, intent, &query, limit,
                );
                let mut batch = bundle_to_source_batch(&bundle);
                apply_doc_purpose_supplements(
                    &facade, &settings, intent, &query, limit, &bundle, &mut batch,
                );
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

/// Build the request rank context over one bundle's rows: adjacency from
/// investigation targets, taxonomy when the domain funnel is on. This is
/// the single construction path shared by production serving, model-free
/// loop snapshots, and frozen-context overrides, so a frozen context
/// built here is exactly the context production would have built.
pub(crate) fn frozen_rank_context(
    bundle: &RetrievalBundle,
    query_text: &str,
    settings: &crate::config::Settings,
) -> Arc<crate::explain::rank::QueryRankContext> {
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
    Arc::new(
        crate::explain::rank::QueryRankContext::from_query_and_rows_with_taxonomy_and_attribution(
            query_text,
            bundle.rows.iter().map(|(item, _)| item),
            &adjacency,
            taxonomy,
            settings.recall.is_test_attribution,
        ),
    )
}

/// Doc/purpose supplements applied once to a source batch: configured
/// document collections and purpose metadata serve only when no grounded
/// code row answered. Shared by the retrieving source and the
/// precomputed-bundle source so supplements apply exactly once per
/// final bundle in both paths, never per intermediate loop round.
fn apply_doc_purpose_supplements(
    facade: &Arc<crate::indexing::IndexFacade>,
    settings: &Arc<crate::config::Settings>,
    intent: crate::query::Intent,
    query: &str,
    limit: usize,
    bundle: &RetrievalBundle,
    batch: &mut SourceBatch,
) {
    // Grounded-row count shared by both supplements below: recall can
    // serve ungrounded lead rows, which are not code answers. Coverage
    // is the deterministic measure.
    let grounded_rows = {
        let grounding_terms = crate::explain::evidence::order_terms(query);
        bundle
            .rows
            .iter()
            .filter(|(item, _)| crate::explain::evidence::coverage_of(item, &grounding_terms) > 0)
            .count()
    };
    // Empty-pool supplement: configured document collections serve
    // verified sections only when neither grounded code rows nor live
    // docs answered, so healthy code routes keep their bytes and docs
    // precedence rules downstream. Read-only: the collection source
    // opens a store only.
    if grounded_rows == 0
        && bundle.docs.is_empty()
        && crate::explain::evidence::wants_docs(intent)
        && settings.documents.enabled
        && !settings.documents.collections.is_empty()
    {
        let terms = crate::explain::docs::required_terms(query);
        let source = crate::explain::adapter::document_source::DocumentCollectionSource::new(
            Arc::clone(settings),
        );
        let (sections, gaps) = source.collect(query, &terms, limit);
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
    // Purpose supplement: deterministic sufficiency requires no grounded
    // code row; purpose docs then answer through the same
    // admission/arbitration rules as live docs. Freshness and gaps ride
    // each record; no model vote.
    if crate::explain::adapter::purpose_source::should_supplement_with_policy(
        grounded_rows,
        crate::explain::evidence::wants_docs(intent),
        settings.recall.purpose_doc_supplement,
    ) {
        let terms = crate::explain::docs::required_terms(query);
        let workspace = crate::query::workspace_dir(settings.workspace_root.as_deref());
        let source = crate::explain::adapter::purpose_source::PurposeMetadataSource::new(
            Arc::clone(facade.document_index()),
            workspace,
        )
        .with_bounded_lookup(settings.recall.purpose_lookup_bounded)
        .with_receipts(settings.index_path.clone());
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
