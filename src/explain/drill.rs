//! Bounded deterministic investigation loop for `explain`.
//!
//! One Codanna-owned coordinator runs wide-first acquisition, evaluates
//! the pool with model-free engine snapshots, plans bounded follow-up
//! lanes with the pure judge-free policy, charges raw inspected cost
//! before dedupe/filter, and admits rows into a ledger that never evicts
//! baseline rows. Protected baseline pins (round-0 served order) and one
//! frozen rank context carry into the single final configured pass.
//! Serving stays read-only: lanes use typed in-process core reads and
//! the shared retrieval owner, never subprocesses or index writes.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::SymbolId;
use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::query::{Freshness, Gap, Intent};
use fluent_concurrency::stream::StreamAbort;

use super::adapter::rank::BaselinePins;
use super::adapter::source::canonical_evidence_id;
use super::docs::DocSection;
use super::evidence::{
    EvidenceItem, collect_doc_candidates, coverage_of, is_definition_kind, is_fixture_path,
    item_from_symbol, merge_leg_doctrine, new_evidence, path_penalty_with_attribution,
    row_identity_key, wants_docs,
};
use super::investigation::{Candidate, LoopRejectCounts, LoopReport, LoopRoundRecord};
use super::policy::{
    EXPLAIN_LOOP_FOLLOWUP_LIMIT, EXPLAIN_LOOP_MAX_ROUND_CHARS, EXPLAIN_LOOP_MAX_ROUNDS,
    EXPLAIN_LOOP_MIN_ROUND_CHARS, EXPLAIN_LOOP_NEIGHBOR_CAP, EXPLAIN_LOOP_OMISSION_LEDGER_CAP,
    EXPLAIN_LOOP_PROTECTED_PIN_LIMIT, EXPLAIN_LOOP_ROUND_ROWS, EXPLAIN_LOOP_SEED_LIMIT,
    EXPLAIN_LOOP_WIDE_LIMIT, LoopActionKind, LoopAdmission, LoopCandidateFacts, LoopFacts,
    PinCandidateFacts, admit_loop_candidate, loop_route_eligible, plan_loop_round,
    select_protected_pins,
};
use super::rank::{QueryShape, conceptual_demotion_fit, task_value_features};
use super::retrieval::{CandidateBudgets, RetrievalBundle};

const DRILL_PHASE: &str = "drilldown";

/// Resolved budget for one explain request. Default-off until calibrated;
/// explicit `--rounds` / `--round-chars` opt in for a single request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExplainLoopConfig {
    pub enabled: bool,
    pub max_rounds: usize,
    pub round_chars: usize,
    /// Include a loop report even when the first pass stops without
    /// drilling (trace/diagnostic requests); default output stays compact.
    pub report_stopped: bool,
    /// Calibration selector: wide-first acquisition only, no follow-up
    /// lanes. Set from `recall.explain_loop_wide_only`.
    pub wide_only: bool,
}

impl ExplainLoopConfig {
    /// Loop disabled, single-pass behavior.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            max_rounds: 1,
            round_chars: 0,
            report_stopped: false,
            wide_only: false,
        }
    }

    /// Resolve effective loop settings from config plus explicit request
    /// overrides, clamping both budgets to their named bounds.
    #[must_use]
    pub fn resolve(settings: &Settings, rounds: Option<usize>, round_chars: Option<usize>) -> Self {
        let explicit = rounds.is_some() || round_chars.is_some();
        let enabled =
            settings.recall.explain_loop || explicit || settings.recall.explain_loop_wide_only;
        let max_rounds = rounds
            .unwrap_or(settings.recall.explain_max_rounds)
            .clamp(1, EXPLAIN_LOOP_MAX_ROUNDS);
        let round_chars = round_chars
            .unwrap_or(settings.recall.explain_round_chars)
            .clamp(EXPLAIN_LOOP_MIN_ROUND_CHARS, EXPLAIN_LOOP_MAX_ROUND_CHARS);
        Self {
            enabled,
            max_rounds,
            round_chars,
            report_stopped: false,
            wide_only: settings.recall.explain_loop_wide_only,
        }
    }

    /// True when this request uses wide retrieval and follow-up rounds.
    #[must_use]
    pub fn active(&self) -> bool {
        self.enabled && self.max_rounds > 1 && !self.wide_only
    }

    /// True for the calibration wide-acquisition-only arm.
    #[must_use]
    pub fn wide_only_active(&self) -> bool {
        self.enabled && self.wide_only
    }

    /// Candidate limit for the initial retrieval pass.
    #[must_use]
    pub fn retrieval_limit(&self, requested: usize) -> usize {
        if self.active() || self.wide_only_active() {
            requested.clamp(
                EXPLAIN_LOOP_WIDE_LIMIT,
                crate::explain::evidence::EXPLAIN_MAX_ITEMS,
            )
        } else {
            requested
        }
    }
}

/// One model-free deterministic snapshot over a candidate pool: the
/// served rows in engine order with provenance facts the loop planner
/// reads. Produced with every model stage disabled, so row labels are
/// unjudged tallies and no judge/producer-confidence state exists here.
#[derive(Debug, Clone)]
pub struct LoopPoolSnapshot {
    /// Served rows in engine order.
    pub served: Vec<EvidenceItem>,
    /// Generic record ids in served order (pin/trim accounting).
    pub served_record_ids: Vec<String>,
    /// Served-row label tallies (all unjudged in model-free mode).
    pub row_labels: std::collections::BTreeMap<String, usize>,
    /// Leg doctrine abstention replayed over this pool.
    pub doctrine_abstained: bool,
    /// Doctrine refusal reasons.
    pub doctrine_reasons: Vec<String>,
    /// Mapped substantiation verdict for this pool.
    pub substantiation: crate::explain::render::Substantiation,
    /// Served documentation sections after admission/arbitration.
    pub docs: Vec<DocSection>,
    /// Trimmed record count from engine selection accounting.
    pub trimmed_count: usize,
    /// Trimmed record ids from engine selection accounting.
    pub trimmed_record_ids: Vec<String>,
}

/// Model-free pool evaluation seam: the coordinator evaluates ledger
/// snapshots with the production engine policies but zero model dials.
pub trait LoopPoolEvaluator {
    /// Evaluate one bundle deterministically at the given limit.
    fn evaluate(
        &self,
        bundle: &RetrievalBundle,
        limit: usize,
    ) -> impl std::future::Future<Output = Result<LoopPoolSnapshot, String>> + Send;
}

/// Owned inputs for one coordinator run. Lane work executes under the
/// shared explain service admission through these owned handles.
pub struct LoopRunInputs {
    /// Serving facade (read-only reads only).
    pub facade: Arc<IndexFacade>,
    /// Request settings snapshot.
    pub settings: Arc<Settings>,
    /// Caller-owned explain service admission.
    pub service: Arc<crate::explain::ExplainService>,
    /// Classified request intent.
    pub intent: Intent,
    /// Question text as asked.
    pub query: String,
    /// Requested serving limit.
    pub limit: usize,
    /// Resolved loop budget for this request.
    pub config: ExplainLoopConfig,
    /// Stream abort token checked at lane boundaries.
    pub abort: StreamAbort,
    /// Investigation deadline checked at lane boundaries.
    pub deadline: std::time::Instant,
    /// Shared acquisition counter (truthful retrieval call accounting).
    pub calls: Arc<AtomicUsize>,
    /// Rank context frozen from the initial ledger.
    pub frozen_context: Arc<crate::explain::rank::QueryRankContext>,
}

/// Coordinator outcome: the final ledger bundle, protected pins for the
/// final pass when the ledger changed, and the frozen rank context.
pub struct LoopOutcome {
    /// Final bundle (ledger rows/docs, merged doctrine, omission ledger).
    pub bundle: RetrievalBundle,
    /// Baseline pins from the round-0 snapshot, when the ledger changed.
    pub pins: Option<Arc<BaselinePins>>,
    /// Whether follow-up lanes changed the ledger.
    pub changed: bool,
    /// The frozen rank context used for every pass of this request.
    pub frozen_context: Arc<crate::explain::rank::QueryRankContext>,
}

fn omitted_candidate(item: &EvidenceItem, reason: &'static str) -> Candidate {
    Candidate {
        evidence_id: canonical_evidence_id(&item.file, item.symbol_id),
        citation: crate::query::citation_label(&item.file, &item.symbol),
        symbol_id: item.symbol_id,
        kind: item.kind.clone(),
        freshness: item.freshness.as_str(),
        phase: DRILL_PHASE,
        reason,
    }
}

fn row_cost(item: &EvidenceItem, citation: &crate::query::Citation) -> usize {
    let cite = crate::query::citation_label(&citation.file, &citation.symbol);
    cite.chars().count()
        + item.kind.chars().count()
        + item.signature.chars().count()
        + item.doc.chars().count()
}

/// Ledger identity set: content identity plus canonical evidence id,
/// mirroring engine reconcile dedupe. Rejected identities are remembered
/// so a rejected row is never re-charged as a fresh omission.
#[derive(Default)]
struct LedgerKeys {
    identities: HashSet<super::evidence::RowIdentity>,
    ids: HashSet<String>,
    rejected: HashSet<super::evidence::RowIdentity>,
}

impl LedgerKeys {
    fn from_rows(rows: &[(EvidenceItem, crate::query::Citation)]) -> Self {
        let mut keys = Self::default();
        for (item, _) in rows {
            keys.insert(item);
        }
        keys
    }

    fn contains(&self, item: &EvidenceItem) -> bool {
        self.identities.contains(&row_identity_key(item))
            || self
                .ids
                .contains(&canonical_evidence_id(&item.file, item.symbol_id))
    }

    fn was_rejected(&self, item: &EvidenceItem) -> bool {
        self.rejected.contains(&row_identity_key(item))
    }

    fn insert(&mut self, item: &EvidenceItem) {
        self.identities.insert(row_identity_key(item));
        self.ids
            .insert(canonical_evidence_id(&item.file, item.symbol_id));
    }

    fn mark_rejected(&mut self, item: &EvidenceItem) {
        self.rejected.insert(row_identity_key(item));
    }
}

/// Per-round charge accumulator: raw inspected cost is charged before
/// dedupe/filter, exactly as materialized.
#[derive(Default)]
struct RoundCharge {
    actions_run: Vec<LoopActionKind>,
    actions_not_run: Vec<LoopActionKind>,
    seeds: Vec<String>,
    chars_inspected: usize,
    chars_admitted: usize,
    rows_inspected: usize,
    rows_added: usize,
    docs_added: usize,
    budget_skipped: usize,
    exhausted: bool,
}

impl RoundCharge {
    fn over_budget(&self, config: &ExplainLoopConfig) -> bool {
        self.exhausted
            || self.rows_inspected > super::policy::EXPLAIN_LOOP_ROUND_INSPECT_CAP
            || self.chars_inspected > config.round_chars
    }
}

/// Coordinator state (owned, moved through service admission per round).
struct Coordinator {
    facade: Arc<IndexFacade>,
    settings: Arc<Settings>,
    intent: Intent,
    query: String,
    config: ExplainLoopConfig,
    abort: StreamAbort,
    deadline: std::time::Instant,
    calls: Arc<AtomicUsize>,
    shape: QueryShape,
    content_terms: Vec<String>,
    order_terms: Vec<String>,
    asks_tests: bool,
    excerpt_cap: usize,
    fixed_target: bool,
    pool_cap: usize,
    ledger_rows: Vec<(EvidenceItem, crate::query::Citation)>,
    ledger_docs: Vec<DocSection>,
    doc_branches: Vec<crate::documents::tree::DocBranchContext>,
    keys: LedgerKeys,
    seen_docs: HashSet<String>,
    doctrine_abstained: bool,
    doctrine_reasons: Vec<String>,
    gaps: Vec<Gap>,
    base_omitted: Vec<Candidate>,
    retained_omitted: Vec<Candidate>,
    omissions_overflow: usize,
    reject_counts: LoopRejectCounts,
    current_limit: usize,
    rounds_used: usize,
}

impl Coordinator {
    #[allow(clippy::too_many_arguments)]
    fn new(
        inputs: &LoopRunInputs,
        base: &RetrievalBundle,
        shape: QueryShape,
        content_terms: Vec<String>,
        order_terms: Vec<String>,
    ) -> Self {
        let keys = LedgerKeys::from_rows(&base.rows);
        let base_unique = keys.identities.len();
        Self {
            facade: Arc::clone(&inputs.facade),
            settings: Arc::clone(&inputs.settings),
            intent: inputs.intent,
            query: inputs.query.clone(),
            config: inputs.config,
            abort: inputs.abort.clone(),
            deadline: inputs.deadline,
            calls: Arc::clone(&inputs.calls),
            shape,
            content_terms,
            order_terms,
            asks_tests: false,
            excerpt_cap: 0,
            fixed_target: false,
            pool_cap: base_unique.max(super::policy::EXPLAIN_LOOP_CANDIDATE_POOL_CAP),
            ledger_rows: base.rows.clone(),
            ledger_docs: base.docs.clone(),
            doc_branches: base.doc_branches.clone(),
            keys,
            seen_docs: base.docs.iter().map(|doc| doc.identity_key()).collect(),
            doctrine_abstained: base.facts.doctrine_abstained,
            doctrine_reasons: base.facts.doctrine_reasons.clone(),
            gaps: base.gaps.clone(),
            base_omitted: base.investigation.omitted_candidates.clone(),
            retained_omitted: Vec::new(),
            omissions_overflow: 0,
            reject_counts: LoopRejectCounts::default(),
            current_limit: 0,
            rounds_used: 1,
        }
    }

    fn stopped(&self) -> bool {
        self.abort.is_cancelled() || std::time::Instant::now() >= self.deadline
    }

    fn retain_omitted(&mut self, candidate: Candidate) {
        if self.retained_omitted.len() < EXPLAIN_LOOP_OMISSION_LEDGER_CAP {
            self.retained_omitted.push(candidate);
        } else {
            self.omissions_overflow += 1;
        }
    }

    fn merge_gap(&mut self, gap: Gap) {
        if !self
            .gaps
            .iter()
            .any(|existing| existing.kind == gap.kind && existing.detail == gap.detail)
        {
            self.gaps.push(gap);
        }
    }

    /// Charge, dedupe, admit, and maybe append one candidate row.
    /// Returns true when admitted into the ledger.
    fn consider_row(
        &mut self,
        item: EvidenceItem,
        citation: crate::query::Citation,
        explicit_identifier_match: bool,
        strict_empty_pool: bool,
        charge: &mut RoundCharge,
    ) -> bool {
        let cost = row_cost(&item, &citation);
        charge.rows_inspected += 1;
        if charge.chars_inspected + cost > self.config.round_chars
            || charge.rows_inspected > super::policy::EXPLAIN_LOOP_ROUND_INSPECT_CAP
        {
            charge.budget_skipped += 1;
            charge.exhausted = true;
            self.reject_counts.record("round-budget");
            self.retain_omitted(omitted_candidate(&item, "round-budget"));
            self.keys.mark_rejected(&item);
            return false;
        }
        charge.chars_inspected += cost;
        if self.keys.contains(&item) || self.keys.was_rejected(&item) {
            self.reject_counts.record("duplicate");
            return false;
        }
        if self.ledger_rows.len() >= self.pool_cap {
            self.reject_counts.record("pool-cap");
            self.retain_omitted(omitted_candidate(&item, "pool-cap"));
            self.keys.mark_rejected(&item);
            return false;
        }
        if charge.rows_added >= EXPLAIN_LOOP_ROUND_ROWS {
            self.reject_counts.record("row-cap");
            self.retain_omitted(omitted_candidate(&item, "row-cap"));
            self.keys.mark_rejected(&item);
            return false;
        }
        let features = task_value_features(&item, &self.shape);
        let facts = LoopCandidateFacts {
            fresh: item.freshness == Freshness::Fresh,
            production_path: path_penalty_with_attribution(
                &item.file,
                &item.symbol,
                item.is_test,
                self.shape.is_test_attribution,
            ) == 0
                && !is_fixture_path(&item.file),
            subject_matches: features.subject_matches,
            grounded_atoms: coverage_of(&item, &self.order_terms),
            grounded_floor: crate::query::term_floor(&self.content_terms),
            explicit_identifier_match,
            demotion_fit: conceptual_demotion_fit(&item, &self.shape),
            asks_tests: self.asks_tests,
            strict_empty_pool,
        };
        match admit_loop_candidate(&facts) {
            LoopAdmission::Admit => {
                self.keys.insert(&item);
                charge.rows_added += 1;
                charge.chars_admitted += cost;
                self.ledger_rows.push((item, citation));
                true
            }
            LoopAdmission::Reject(reason) => {
                self.reject_counts.record(reason);
                self.retain_omitted(omitted_candidate(&item, reason));
                self.keys.mark_rejected(&item);
                false
            }
        }
    }

    /// Charge, dedupe, and maybe append one documentation section.
    fn consider_doc(
        &mut self,
        doc: DocSection,
        doc_terms: &[String],
        charge: &mut RoundCharge,
    ) -> bool {
        let cost = doc.citation().chars().count() + doc.text.chars().count();
        charge.rows_inspected += 1;
        if charge.chars_inspected + cost > self.config.round_chars
            || charge.rows_inspected > super::policy::EXPLAIN_LOOP_ROUND_INSPECT_CAP
        {
            charge.budget_skipped += 1;
            charge.exhausted = true;
            self.reject_counts.record("round-budget");
            return false;
        }
        charge.chars_inspected += cost;
        if !self.seen_docs.insert(doc.identity_key()) {
            self.reject_counts.record("duplicate");
            return false;
        }
        if !(doc.store_verified || crate::explain::docs::qualifies(&doc, doc_terms)) {
            // Recorded below as a reject; the identity stays claimed so
            // the same section is not re-inspected next round.
            self.reject_counts.record("unrelated");
            return false;
        }
        charge.docs_added += 1;
        charge.chars_admitted += cost;
        self.ledger_docs.push(doc);
        true
    }

    fn lane_seeds(&self, snapshot: &LoopPoolSnapshot) -> Vec<EvidenceItem> {
        snapshot
            .served
            .iter()
            .filter(|item| task_value_features(item, &self.shape).subject_matches > 0)
            .take(EXPLAIN_LOOP_SEED_LIMIT)
            .cloned()
            .collect()
    }

    fn trait_seeds(&self, snapshot: &LoopPoolSnapshot) -> Vec<EvidenceItem> {
        let mut out = Vec::new();
        for item in snapshot.served.iter().take(8) {
            let Some(id) = SymbolId::new(item.symbol_id) else {
                continue;
            };
            if let Some(symbol) = self.facade.get_symbol(id)
                && matches!(
                    symbol.kind,
                    crate::SymbolKind::Trait | crate::SymbolKind::Interface
                )
            {
                out.push(item.clone());
                if out.len() >= EXPLAIN_LOOP_SEED_LIMIT {
                    break;
                }
            }
        }
        out
    }

    /// Seed citations an action actually drills, in execution order.
    fn drilled_seeds(&self, kind: LoopActionKind, snapshot: &LoopPoolSnapshot) -> Vec<String> {
        let seeds = match kind {
            LoopActionKind::ExpandCallees | LoopActionKind::ExpandCallers => {
                self.lane_seeds(snapshot)
            }
            LoopActionKind::ExpandImplementations => self.trait_seeds(snapshot),
            _ => Vec::new(),
        };
        seeds
            .iter()
            .map(|seed| crate::query::citation_label(&seed.file, &seed.symbol))
            .collect()
    }

    fn uncovered(&self, served: &[EvidenceItem]) -> (usize, Vec<String>) {
        let groups = crate::query::query_term_groups(&self.content_terms);
        let mut uncovered_groups = Vec::new();
        for group in &groups {
            let grounded = served.iter().any(|item| {
                let tokens = crate::query::text_token_forms(&format!(
                    "{} {} {} {}",
                    item.symbol, item.signature, item.doc, item.file
                ));
                group.iter().any(|form| tokens.contains(form))
            });
            if !grounded {
                uncovered_groups.push(group);
            }
        }
        let terms: Vec<String> = self
            .content_terms
            .iter()
            .filter(|term| {
                let forms = crate::query::term_forms(term);
                uncovered_groups
                    .iter()
                    .any(|group| forms.iter().any(|form| group.contains(form)))
            })
            .cloned()
            .collect();
        (uncovered_groups.len(), terms)
    }

    fn execute_lane(
        &mut self,
        kind: LoopActionKind,
        snapshot: &LoopPoolSnapshot,
        strict_empty_pool: bool,
        charge: &mut RoundCharge,
    ) {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match kind {
            LoopActionKind::VerifyOmissions => {
                let omitted_ids: Vec<u32> = self
                    .base_omitted
                    .iter()
                    .take(EXPLAIN_LOOP_NEIGHBOR_CAP * 2)
                    .map(|omitted| omitted.symbol_id)
                    .collect();
                for omitted_id in omitted_ids {
                    if self.stopped() || charge.over_budget(&self.config) {
                        break;
                    }
                    let target = crate::retrieve::name_target(&format!("symbol_id:{omitted_id}"));
                    if let Ok(set) =
                        crate::retrieve::lookup_symbols_core(&self.facade, &target, None)
                    {
                        for symbol in &set.symbols {
                            let (item, citation) = item_from_symbol(
                                &self.settings,
                                symbol,
                                Vec::new(),
                                Vec::new(),
                                self.excerpt_cap,
                            );
                            self.consider_row(item, citation, true, strict_empty_pool, charge);
                        }
                    }
                }
            }
            LoopActionKind::ExpandCallees | LoopActionKind::ExpandCallers => {
                let relation = if kind == LoopActionKind::ExpandCallees {
                    crate::RelationKind::Calls
                } else {
                    crate::RelationKind::CalledBy
                };
                for seed in self.lane_seeds(snapshot) {
                    if self.stopped() || charge.over_budget(&self.config) {
                        break;
                    }
                    let Some(seed_id) = SymbolId::new(seed.symbol_id) else {
                        continue;
                    };
                    if self.facade.get_symbol(seed_id).is_none() {
                        continue;
                    }
                    if let Ok(page) = crate::retrieve::symbol_neighbors(
                        &self.facade,
                        seed_id,
                        relation,
                        EXPLAIN_LOOP_NEIGHBOR_CAP,
                    ) {
                        for (symbol, _metadata) in &page.entries {
                            let (item, citation) = item_from_symbol(
                                &self.settings,
                                symbol,
                                Vec::new(),
                                Vec::new(),
                                self.excerpt_cap,
                            );
                            self.consider_row(item, citation, true, strict_empty_pool, charge);
                        }
                    }
                }
            }
            LoopActionKind::ExpandImplementations => {
                for seed in self.trait_seeds(snapshot) {
                    if self.stopped() || charge.over_budget(&self.config) {
                        break;
                    }
                    let Some(seed_id) = SymbolId::new(seed.symbol_id) else {
                        continue;
                    };
                    if let Ok(page) = crate::retrieve::trait_implementations(
                        &self.facade,
                        seed_id,
                        EXPLAIN_LOOP_NEIGHBOR_CAP,
                    ) {
                        for symbol in &page.implementors {
                            let (item, citation) = item_from_symbol(
                                &self.settings,
                                symbol,
                                Vec::new(),
                                Vec::new(),
                                self.excerpt_cap,
                            );
                            self.consider_row(item, citation, true, strict_empty_pool, charge);
                        }
                    }
                }
            }
            LoopActionKind::ReadDocsSections => {
                let (_groups, terms) = self.uncovered(&snapshot.served);
                if terms.is_empty() || !wants_docs(self.intent) {
                    return;
                }
                let doc_query = terms.join(" ");
                let proxy = new_evidence(&doc_query);
                let collected =
                    collect_doc_candidates(&self.settings, self.intent, &doc_query, &proxy);
                for gap in collected.gaps {
                    self.merge_gap(gap);
                }
                self.doc_branches.extend(collected.branches);
                let doc_terms = crate::explain::docs::required_terms(&doc_query);
                for doc in collected.docs {
                    if self.stopped() || charge.over_budget(&self.config) {
                        break;
                    }
                    self.consider_doc(doc, &doc_terms, charge);
                }
            }
            LoopActionKind::SearchUncoveredTerms => {
                let (_groups, terms) = self.uncovered(&snapshot.served);
                if terms.is_empty() {
                    return;
                }
                let follow_query = terms.join(" ");
                let follow = crate::explain::retrieval::retrieve_candidates_with_budgets(
                    &self.facade,
                    &self.settings,
                    self.intent,
                    &follow_query,
                    EXPLAIN_LOOP_FOLLOWUP_LIMIT,
                    CandidateBudgets::bounded_probe(
                        EXPLAIN_LOOP_FOLLOWUP_LIMIT,
                        EXPLAIN_LOOP_FOLLOWUP_LIMIT,
                    ),
                );
                let merged = merge_leg_doctrine(
                    self.doctrine_abstained,
                    &self.doctrine_reasons,
                    follow.facts.doctrine_abstained,
                    &follow.facts.doctrine_reasons,
                );
                self.doctrine_abstained = merged.0;
                self.doctrine_reasons = merged.1;
                for gap in follow.gaps.iter().chain(follow.doc_gaps.iter()) {
                    self.merge_gap(gap.clone());
                }
                self.doc_branches.extend(follow.doc_branches.clone());
                for (item, citation) in follow.rows {
                    if self.stopped() || charge.over_budget(&self.config) {
                        break;
                    }
                    self.consider_row(item, citation, false, strict_empty_pool, charge);
                }
                let doc_terms = crate::explain::docs::required_terms(&follow_query);
                for doc in follow.docs {
                    if self.stopped() || charge.over_budget(&self.config) {
                        break;
                    }
                    self.consider_doc(doc, &doc_terms, charge);
                }
            }
        }
    }

    fn build_facts(
        &self,
        snapshot: &LoopPoolSnapshot,
        base: &RetrievalBundle,
        attempted_mask: u8,
    ) -> LoopFacts {
        let card_present = base.card_text.is_some() || base.facts.card_text.is_some();
        let route_eligible = loop_route_eligible(
            self.intent,
            base.head_complete,
            base.facts.list_only,
            card_present,
            &base.facts.scope,
            self.fixed_target,
            self.current_limit,
        );
        let top = snapshot.served.first();
        let top_subject = top
            .map(|item| task_value_features(item, &self.shape).subject_matches)
            .unwrap_or(0);
        let pool_max = self
            .ledger_rows
            .iter()
            .map(|(item, _)| task_value_features(item, &self.shape).subject_matches)
            .max()
            .unwrap_or(0);
        let domain_agreed = match top {
            Some(item) => {
                item.domain.is_none()
                    || base.facts.domain == "general"
                    || item.domain.as_deref() == Some(base.facts.domain.as_str())
            }
            None => false,
        };
        let (uncovered_count, _terms) = self.uncovered(&snapshot.served);
        LoopFacts {
            route_eligible: route_eligible && self.config.max_rounds > 0,
            limit: self.current_limit,
            rounds_used: self.rounds_used,
            max_rounds: self.config.max_rounds,
            candidate_count: self.ledger_rows.len(),
            subject_terms: self.shape.subject_terms.len(),
            required_subject_floor: crate::query::term_floor(&self.content_terms),
            top_subject_matches: top_subject,
            pool_max_subject: pool_max,
            top_contentful: top
                .is_some_and(|item| !item.signature.is_empty() || !item.doc.is_empty()),
            top_fresh: top.is_some_and(|item| item.freshness == Freshness::Fresh),
            top_multi_leg: top.is_some_and(|item| item.recall_rungs.len() >= 2),
            domain_agreed,
            docs_grounded: !snapshot.docs.is_empty(),
            doctrine_abstained: snapshot.doctrine_abstained,
            substantiated: matches!(
                snapshot.substantiation,
                crate::explain::render::Substantiation::Grounded
                    | crate::explain::render::Substantiation::DocsOnly
            ),
            uncovered_term_groups: uncovered_count,
            actionable_omitted_targets: self.base_omitted.len(),
            has_exact_targets: !base.investigation.targets.is_empty(),
            has_type_or_trait_seed: !self.trait_seeds(snapshot).is_empty(),
            wants_callers: crate::query::interpret_structure(&self.query).operation
                == crate::query::Operation::ListCallers,
            docs_wanted: wants_docs(self.intent),
            attempted_mask,
            wide_survey_done: true,
            wide_survey_only: self.config.wide_only,
        }
    }
}

// Coordinator loop-carried fields are threaded through these thread-local
// style slots on the struct via extension fields below.
impl Coordinator {
    fn ledger_bundle(&self, base: &RetrievalBundle) -> RetrievalBundle {
        let mut bundle = base.fresh_clone();
        bundle.rows = self.ledger_rows.clone();
        bundle.docs = self.ledger_docs.clone();
        bundle.doc_branches = self.doc_branches.clone();
        bundle.facts.doctrine_abstained = self.doctrine_abstained;
        bundle.facts.doctrine_reasons = self.doctrine_reasons.clone();
        bundle.gaps = self.gaps.clone();
        let mut omitted = self.base_omitted.clone();
        omitted.extend(self.retained_omitted.iter().cloned());
        bundle.investigation.omitted_candidates = omitted;
        bundle
    }
}

/// Run the bounded investigation coordinator over an already-acquired
/// wide-first base bundle. Round zero evaluates the base pool
/// model-free; follow-up rounds execute planned lanes under service
/// admission until the pure policy stops, the round cap binds, or the
/// abort/deadline stops iteration. The base bundle is never mutated.
#[allow(unused_assignments)] // initial reason is replaced by the first plan
pub async fn run_investigation_loop<E: LoopPoolEvaluator>(
    evaluator: &E,
    inputs: &LoopRunInputs,
    base_bundle: RetrievalBundle,
) -> Result<LoopOutcome, String> {
    let content = crate::query::query_content(&inputs.query);
    let focused = content.focused.clone();
    let content_terms = content.content_terms.clone();
    let shape = QueryShape::from_content(&content)
        .with_is_test_attribution(inputs.settings.recall.is_test_attribution);
    let order_terms = super::evidence::order_terms(&focused);

    let mut coordinator = Coordinator::new(
        inputs,
        &base_bundle,
        shape,
        content_terms.clone(),
        order_terms,
    );
    coordinator.asks_tests = crate::query::query_asks_for_tests(&content_terms);
    coordinator.excerpt_cap = inputs.settings.models.decision.max_excerpt_chars.max(1);
    coordinator.fixed_target = crate::query::is_exact_id_query(&inputs.query)
        || crate::query::is_path_query(&inputs.query);
    coordinator.current_limit = inputs.limit;
    coordinator.rounds_used = 1;

    let wide_limit = inputs.config.retrieval_limit(inputs.limit);
    let mut report = LoopReport {
        decision: "stop".to_string(),
        reason: String::new(),
        max_rounds: inputs.config.max_rounds,
        rounds_used: 1,
        retrieval_limit: wide_limit,
        round_chars: inputs.config.round_chars,
        chars_per_round: Vec::new(),
        seeds: Vec::new(),
        rows_added: 0,
        docs_added: 0,
        rounds: Vec::new(),
        reject_counts: LoopRejectCounts::default(),
        wide_survey_rows_inspected: base_bundle.rows.len(),
        omissions_retained: 0,
        omissions_overflow: 0,
    };

    let mut snapshot = evaluator
        .evaluate(&coordinator.ledger_bundle(&base_bundle), inputs.limit)
        .await?;
    let snapshot0 = snapshot.clone();
    let mut final_reason = "substantiated".to_string();
    let mut deadline_hit = false;
    let mut budget_exhausted = false;
    let mut attempted_mask: u8 = 0;

    loop {
        if inputs.abort.is_cancelled() {
            final_reason = "aborted".to_string();
            break;
        }
        if std::time::Instant::now() >= inputs.deadline {
            final_reason = "deadline".to_string();
            deadline_hit = true;
            break;
        }
        coordinator.rounds_used = report.rounds_used;
        let facts = coordinator.build_facts(&snapshot, &base_bundle, attempted_mask);
        let plan = plan_loop_round(&facts);
        report.decision = if plan.is_stop() { "stop" } else { "drill" }.to_string();
        if let Some(reason) = plan.stop_reason {
            final_reason = reason.to_string();
            break;
        }
        if plan.actions.is_empty() {
            final_reason = "no-unattempted-action".to_string();
            break;
        }
        for action in &plan.actions {
            attempted_mask |= action.kind.bit();
        }
        // Record lane seeds and executed lanes at execution time so a stop
        // before a planned lane never reports it as run or its seeds as
        // drilled.
        let strict_empty_pool = coordinator.ledger_rows.is_empty();
        let snapshot_for_lanes = snapshot.clone();
        let actions: Vec<LoopActionKind> = plan.actions.iter().map(|a| a.kind).collect();
        let service = Arc::clone(&inputs.service);
        let moved = service
            .run_blocking(move || {
                let mut charge = RoundCharge::default();
                for (position, kind) in actions.iter().enumerate() {
                    if coordinator.stopped() {
                        charge
                            .actions_not_run
                            .extend_from_slice(&actions[position..]);
                        break;
                    }
                    charge
                        .seeds
                        .extend(coordinator.drilled_seeds(*kind, &snapshot_for_lanes));
                    charge.actions_run.push(*kind);
                    coordinator.execute_lane(
                        *kind,
                        &snapshot_for_lanes,
                        strict_empty_pool,
                        &mut charge,
                    );
                    if charge.exhausted || coordinator.stopped() {
                        charge
                            .actions_not_run
                            .extend_from_slice(&actions[position + 1..]);
                        break;
                    }
                }
                (coordinator, charge)
            })
            .await
            .map_err(|error| format!("loop lane execution failed: {error}"))?;
        coordinator = moved.0;
        let charge = moved.1;
        budget_exhausted |= charge.exhausted;
        report.rounds_used += 1;
        report.chars_per_round.push(charge.chars_inspected);
        report.rows_added += charge.rows_added;
        report.docs_added += charge.docs_added;
        for seed in &charge.seeds {
            if report.seeds.len() < EXPLAIN_LOOP_SEED_LIMIT * EXPLAIN_LOOP_MAX_ROUNDS {
                report.seeds.push(seed.clone());
            }
        }
        report.rounds.push(LoopRoundRecord {
            round: report.rounds_used,
            actions: charge.actions_run,
            actions_not_run: charge.actions_not_run,
            chars_inspected: charge.chars_inspected,
            chars_admitted: charge.chars_admitted,
            rows_inspected: charge.rows_inspected,
            rows_added: charge.rows_added,
            docs_added: charge.docs_added,
            budget_skipped: charge.budget_skipped,
        });
        snapshot = evaluator
            .evaluate(&coordinator.ledger_bundle(&base_bundle), inputs.limit)
            .await?;
        if inputs.abort.is_cancelled() {
            final_reason = "aborted".to_string();
            break;
        }
        if std::time::Instant::now() >= inputs.deadline {
            final_reason = "deadline".to_string();
            deadline_hit = true;
            break;
        }
    }

    // Merge coordinator reject tallies accumulated in its state.
    report.reject_counts = {
        let mut counts = report.reject_counts;
        let state = &coordinator.reject_counts;
        counts.stale += state.stale;
        counts.fixture += state.fixture;
        counts.kind_demoted += state.kind_demoted;
        counts.unrelated += state.unrelated;
        counts.pool_cap += state.pool_cap;
        counts.row_cap += state.row_cap;
        counts.round_budget += state.round_budget;
        counts.duplicate += state.duplicate;
        counts
    };
    report.omissions_retained = coordinator.retained_omitted.len();
    report.omissions_overflow = coordinator.omissions_overflow;
    report.reason = final_reason.clone();
    let changed = report.rows_added > 0 || report.docs_added > 0;
    report.decision = if changed { "drill" } else { "stop" }.to_string();

    let ungrounded = matches!(
        snapshot.substantiation,
        crate::explain::render::Substantiation::Ungrounded { .. }
    );
    if deadline_hit {
        coordinator.merge_gap(Gap {
            kind: "investigation-deadline".to_string(),
            detail: "investigation deadline reached; serving the current candidate pool"
                .to_string(),
        });
    } else if final_reason == "round-cap" && ungrounded {
        coordinator.merge_gap(Gap {
            kind: "loop-round-cap".to_string(),
            detail: "investigation round cap reached with no substantiated pool".to_string(),
        });
    } else if budget_exhausted && ungrounded {
        coordinator.merge_gap(Gap {
            kind: "loop-budget-cap".to_string(),
            detail: "investigation round budget exhausted with no substantiated pool".to_string(),
        });
    }
    if coordinator.omissions_overflow > 0 {
        coordinator.merge_gap(Gap {
            kind: "loop-omission-cap".to_string(),
            detail: format!(
                "{} omitted candidate(s) beyond the retention cap; exact overflow in the loop report",
                coordinator.omissions_overflow
            ),
        });
    }

    let pins = if changed {
        let pin_facts: Vec<PinCandidateFacts> = snapshot0
            .served
            .iter()
            .map(|item| PinCandidateFacts {
                fresh: item.freshness == Freshness::Fresh,
                contentful: !item.signature.is_empty() || !item.doc.is_empty(),
                production_path: path_penalty_with_attribution(
                    &item.file,
                    &item.symbol,
                    item.is_test,
                    coordinator.shape.is_test_attribution,
                ) == 0
                    && !is_fixture_path(&item.file),
                subject_matches: task_value_features(item, &coordinator.shape).subject_matches,
                grounded_atoms: coverage_of(item, &coordinator.order_terms),
                grounded_floor: crate::query::term_floor(&coordinator.content_terms),
                definition_or_operation_kind_fit: is_definition_kind(&item.kind),
                asks_tests: coordinator.asks_tests,
            })
            .collect();
        let selected =
            select_protected_pins(&pin_facts, EXPLAIN_LOOP_PROTECTED_PIN_LIMIT, inputs.limit);
        if selected.is_empty() {
            None
        } else {
            Some(Arc::new(BaselinePins::from_ordered_ids(
                selected
                    .iter()
                    .map(|index| snapshot0.served_record_ids[*index].clone()),
            )))
        }
    } else {
        None
    };

    let mut final_bundle = coordinator.ledger_bundle(&base_bundle);
    if report.rounds_used > 1 || inputs.config.report_stopped {
        final_bundle.investigation.loop_report = Some(report);
    }
    Ok(LoopOutcome {
        bundle: final_bundle,
        pins,
        changed,
        frozen_context: Arc::clone(&inputs.frozen_context),
    })
}
