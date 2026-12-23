//! Bounded deterministic drill-down loop for `explain`.
//!
//! When active, a wide candidate survey (`EXPLAIN_LOOP_WIDE_LIMIT`) runs
//! through the shared retrieval owner before the pure stopping rule over
//! deterministic facts (subject-max agreement, contentful/fresh top
//! evidence, abstention and fixed-route signals) decides whether to follow
//! up. Follow-up rounds stay read-only and bounded by the configured round
//! count and per-round raw retrieval character budget; every kept row and
//! citation pair comes from the existing live-verified row builders, and
//! every rejected or over-budget candidate lands in the omission ledger or
//! a named gap. Model stages stay advisory through existing engine seams; loop never dials.

use std::collections::HashSet;

use crate::SymbolId;
use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::query::{Freshness, Gap, Intent, text_token_forms};

use super::adapter::source::canonical_evidence_id;
use super::docs::DocSection;
use super::evidence::{
    EvidenceItem, collect_doc_candidates, coverage_of, is_fixture_path, item_from_symbol,
    new_evidence, path_penalty, row_identity_key, wants_docs,
};
use super::investigation::{Candidate, LoopReport};
use super::policy::{
    DrillDecision, DrillFacts, EXPLAIN_LOOP_FOLLOWUP_LIMIT, EXPLAIN_LOOP_MAX_ROUND_CHARS,
    EXPLAIN_LOOP_MAX_ROUNDS, EXPLAIN_LOOP_MIN_ROUND_CHARS, EXPLAIN_LOOP_NEIGHBOR_CAP,
    EXPLAIN_LOOP_ROUND_ROWS, EXPLAIN_LOOP_SEED_LIMIT, EXPLAIN_LOOP_WIDE_LIMIT, drill_decision,
};
use super::rank::{QueryShape, task_value_features};
use super::retrieval::RetrievalBundle;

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
        }
    }

    /// Resolve effective loop settings from config plus explicit request
    /// overrides, clamping both budgets to their named bounds.
    #[must_use]
    pub fn resolve(settings: &Settings, rounds: Option<usize>, round_chars: Option<usize>) -> Self {
        let explicit = rounds.is_some() || round_chars.is_some();
        let enabled = settings.recall.explain_loop || explicit;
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
        }
    }

    /// True when this request uses wide retrieval and follow-up rounds.
    #[must_use]
    pub fn active(&self) -> bool {
        self.enabled && self.max_rounds > 1
    }

    /// Candidate limit for the initial retrieval pass.
    #[must_use]
    pub fn retrieval_limit(&self, requested: usize) -> usize {
        if self.active() {
            requested
                .max(EXPLAIN_LOOP_WIDE_LIMIT)
                .min(crate::explain::evidence::EXPLAIN_MAX_ITEMS)
        } else {
            requested
        }
    }
}

struct RoundCandidate {
    item: EvidenceItem,
    citation: crate::query::Citation,
    origin_priority: u8,
    neighbor: bool,
    subject_matches: usize,
    grounded_atoms: usize,
    domain_witness: u8,
}

struct RoundOutcome {
    rows: Vec<(EvidenceItem, crate::query::Citation)>,
    docs: Vec<DocSection>,
    doc_branches: Vec<crate::documents::tree::DocBranchContext>,
    doc_gaps: Vec<Gap>,
    gaps: Vec<Gap>,
    omitted: Vec<Candidate>,
    chars_used: usize,
}

fn omitted_candidate(item: &EvidenceItem, reason: &'static str) -> Candidate {
    Candidate {
        evidence_id: canonical_evidence_id(&item.file, item.symbol_id),
        citation: format!("{} :: {}", item.file, item.symbol),
        symbol_id: item.symbol_id,
        kind: item.kind.clone(),
        freshness: item.freshness.as_str(),
        phase: DRILL_PHASE,
        reason,
    }
}

fn row_cost(item: &EvidenceItem, citation: &crate::query::Citation) -> usize {
    let cite = format!("{} :: {}", citation.file, citation.symbol);
    cite.chars().count() + item.signature.chars().count() + item.doc.chars().count()
}

fn asks_for_tests(content_terms: &[String]) -> bool {
    content_terms.iter().any(|term| {
        matches!(
            term.to_lowercase().as_str(),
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
    })
}

/// Evaluate the deterministic confidence/stopping facts over the current
/// candidate pool.
fn evaluate_facts(
    bundle: &RetrievalBundle,
    shape: &QueryShape,
    order_terms: &[String],
) -> DrillFacts {
    let head_complete = bundle.head_complete
        || bundle.facts.list_only
        || bundle.card_text.is_some()
        || bundle.facts.card_text.is_some()
        || matches!(
            bundle.facts.scope.as_str(),
            "file" | "document" | "project" | "single-symbol"
        );
    let abstention_gap = bundle.facts.doctrine_abstained
        || bundle.gaps.iter().any(|gap| {
            matches!(
                gap.kind.as_str(),
                "abstain" | "no-relevant-hit" | "synthesis-withheld"
            )
        });
    // Documentation alone answers only when there are no code candidates;
    // beside a code pool, docs are evidence but not a stopping signal.
    let docs_present = !bundle.docs.is_empty() && bundle.rows.is_empty();
    if bundle.rows.is_empty() {
        return DrillFacts {
            head_complete,
            docs_present,
            candidates: 0,
            subject_terms: shape.subject_terms.len(),
            top_subject_matches: 0,
            pool_max_subject: 0,
            top_contentful: false,
            top_fresh: false,
            top_grounded_atoms: 0,
            abstention_gap,
        };
    }
    let mut best_index = 0usize;
    let mut best_key: Option<(Vec<i64>, bool)> = None;
    for (index, (item, _)) in bundle.rows.iter().enumerate() {
        let key = super::rank::task_value_key(item, shape).ordered_values();
        let fresh = item.freshness == Freshness::Fresh;
        let better = match &best_key {
            None => true,
            Some((best, best_fresh)) => {
                let cmp = key.cmp(best);
                cmp == std::cmp::Ordering::Greater
                    || (cmp == std::cmp::Ordering::Equal && fresh && !best_fresh)
            }
        };
        if better {
            best_key = Some((key, fresh));
            best_index = index;
        }
    }
    let (top, _) = &bundle.rows[best_index];
    let top_features = task_value_features(top, shape);
    let pool_max_subject = bundle
        .rows
        .iter()
        .map(|(item, _)| task_value_features(item, shape).subject_matches)
        .max()
        .unwrap_or(0);
    DrillFacts {
        head_complete,
        docs_present,
        candidates: bundle.rows.len(),
        subject_terms: shape.subject_terms.len(),
        top_subject_matches: top_features.subject_matches,
        pool_max_subject,
        top_contentful: top_features.contentful > 0,
        top_fresh: top.freshness == Freshness::Fresh,
        top_grounded_atoms: coverage_of(top, order_terms),
        abstention_gap,
    }
}

fn select_seeds(
    bundle: &RetrievalBundle,
    shape: &QueryShape,
    order_terms: &[String],
    attempted: &HashSet<u32>,
) -> Vec<EvidenceItem> {
    let pool_max = bundle
        .rows
        .iter()
        .map(|(item, _)| task_value_features(item, shape).subject_matches)
        .max()
        .unwrap_or(0);
    if pool_max == 0 {
        return Vec::new();
    }
    let mut candidates: Vec<(usize, &EvidenceItem)> = bundle
        .rows
        .iter()
        .enumerate()
        .map(|(index, (item, _))| (index, item))
        .filter(|(_, item)| {
            !attempted.contains(&item.symbol_id)
                && task_value_features(item, shape).subject_matches == pool_max
        })
        .collect();
    candidates.sort_by(|(left_index, left), (right_index, right)| {
        let left_key = super::rank::task_value_key(left, shape).ordered_values();
        let right_key = super::rank::task_value_key(right, shape).ordered_values();
        right_key
            .cmp(&left_key)
            .then_with(|| coverage_of(right, order_terms).cmp(&coverage_of(left, order_terms)))
            .then_with(|| left_index.cmp(right_index))
    });
    candidates
        .into_iter()
        .take(EXPLAIN_LOOP_SEED_LIMIT)
        .map(|(_, item)| item.clone())
        .collect()
}

fn doc_mentions_seed_and_question(
    doc: &DocSection,
    seed_symbol: &str,
    content_terms: &[String],
) -> bool {
    let tokens = text_token_forms(&format!("{} {}", doc.heading, doc.text));
    let seed_forms = crate::query::term_forms(seed_symbol);
    let seed_hit = seed_forms.iter().any(|form| tokens.contains(form));
    if !seed_hit {
        return false;
    }
    if content_terms.is_empty() {
        return true;
    }
    content_terms.iter().any(|term| {
        crate::query::term_forms(term)
            .iter()
            .any(|form| tokens.contains(form))
    })
}

/// Collect one bounded follow-up round for the selected seeds.
#[allow(clippy::too_many_arguments)]
fn collect_round(
    facade: &IndexFacade,
    settings: &Settings,
    focused_query: &str,
    content_terms: &[String],
    intent: Intent,
    seeds: &[EvidenceItem],
    survey_rows: &[(EvidenceItem, crate::query::Citation)],
    bundle: &RetrievalBundle,
    config: ExplainLoopConfig,
) -> RoundOutcome {
    let excerpt_cap = settings.models.decision.max_excerpt_chars.max(1);
    let shape = QueryShape::from_content(&crate::query::query_content(focused_query));
    let order_terms = super::evidence::order_terms(focused_query);
    let asks_tests = asks_for_tests(content_terms);

    let existing_ids: HashSet<u32> = bundle.rows.iter().map(|(item, _)| item.symbol_id).collect();
    let existing_identities: HashSet<_> = bundle
        .rows
        .iter()
        .map(|(item, _)| row_identity_key(item))
        .collect();
    let existing_docs: HashSet<(String, String)> = bundle
        .docs
        .iter()
        .map(|doc| (doc.file.clone(), doc.heading.clone()))
        .collect();

    let mut seen_ids = existing_ids.clone();
    let mut seen_identities = existing_identities.clone();
    let mut seen_docs = existing_docs;
    let mut rows: Vec<RoundCandidate> = Vec::new();
    let mut docs: Vec<(DocSection, u8)> = Vec::new();
    let mut doc_branches = Vec::new();
    let doc_gaps = Vec::new();
    let best_existing_key = bundle
        .rows
        .iter()
        .map(|(item, _)| super::rank::task_value_key(item, &shape).ordered_values())
        .max();
    let mut gaps = Vec::new();
    let mut omitted = Vec::new();
    let mut rejected_counts: std::collections::BTreeMap<&'static str, usize> =
        std::collections::BTreeMap::new();
    let mut docs_filtered = 0usize;
    let mut followup_capped = 0usize;
    let mut followup_inspected = 0usize;

    let mut consider_row = |item: EvidenceItem,
                            citation: crate::query::Citation,
                            origin_priority: u8,
                            neighbor: bool| {
        let id = item.symbol_id;
        if !seen_ids.insert(id) || !seen_identities.insert(row_identity_key(&item)) {
            return;
        }
        if item.freshness != Freshness::Fresh {
            *rejected_counts.entry("stale").or_insert(0) += 1;
            return;
        }
        if path_penalty(&item.file, &item.symbol) > 0 || is_fixture_path(&item.file) {
            if !asks_tests && !(neighbor && intent == Intent::CallerSeeking) {
                *rejected_counts.entry("fixture").or_insert(0) += 1;
                return;
            }
        }
        let features = task_value_features(&item, &shape);
        let grounded = coverage_of(&item, &order_terms);
        // Hard filter: wide-survey and follow-up-query rows must name a
        // structured subject term; only verified graph neighbors of a
        // subject-matched seed may enter on the edge alone.
        let allowed = features.subject_matches > 0
            || (neighbor
                && matches!(
                    intent,
                    Intent::CallerSeeking | Intent::Conceptual | Intent::Unknown
                ));
        if !allowed {
            *rejected_counts.entry("unrelated").or_insert(0) += 1;
            return;
        }
        // Non-eviction guard: only candidates that outrank the current
        // deterministic top row on the shared task-value key may enter the
        // pool. Additions that would only sit in the tail are not admitted.
        let candidate_key = super::rank::task_value_key(&item, &shape).ordered_values();
        if let Some(best) = &best_existing_key
            && candidate_key <= *best
        {
            *rejected_counts.entry(">top").or_insert(0) += 1;
            return;
        }
        rows.push(RoundCandidate {
            item,
            citation,
            origin_priority,
            neighbor,
            subject_matches: features.subject_matches,
            grounded_atoms: grounded,
            domain_witness: features.domain_witness,
        });
    };

    // Wide first-pass survey rows: every additional candidate is filtered
    // hard by the same relevance predicate and counted under the round
    // budget; rows already present in the base pool are skipped by identity.
    for (item, citation) in survey_rows {
        consider_row(item.clone(), citation.clone(), 1, false);
    }

    for (seed_index, seed) in seeds.iter().enumerate() {
        let Some(seed_id) = SymbolId::new(seed.symbol_id) else {
            continue;
        };
        let Some(seed_symbol) = facade.get_symbol(seed_id) else {
            gaps.push(Gap {
                kind: "drilldown-unresolved-seed".to_string(),
                detail: format!(
                    "candidate seed {} :: {} has no indexed symbol body",
                    seed.file, seed.symbol
                ),
            });
            continue;
        };

        // Exact symbol neighborhood: describe (signature/doc/freshness) via
        // the existing live-verified row builder plus calls/callers graph
        // reads. Caller-seeking prefers callers; mechanism questions prefer
        // callees. Neighbors stay capped and deterministic.
        let callers = facade.get_calling_functions(seed_id);
        let callees = facade.get_called_functions(seed_id);
        let mut neighbors: Vec<(u8, crate::Symbol)> = Vec::new();
        match intent {
            Intent::CallerSeeking => {
                neighbors.extend(callers.into_iter().map(|symbol| (0u8, symbol)));
                neighbors.extend(callees.into_iter().map(|symbol| (1u8, symbol)));
            }
            Intent::Conceptual | Intent::Unknown => {
                neighbors.extend(callees.into_iter().map(|symbol| (0u8, symbol)));
                neighbors.extend(callers.into_iter().map(|symbol| (1u8, symbol)));
            }
            _ => {}
        }
        neighbors.sort_by_key(|(priority, symbol)| {
            (
                symbol.is_test == Some(true),
                path_penalty(&symbol.file_path, &symbol.name),
                *priority,
                symbol.id.value(),
            )
        });
        neighbors.dedup_by_key(|(_, symbol)| symbol.id.value());
        for (priority, symbol) in neighbors.into_iter().take(EXPLAIN_LOOP_NEIGHBOR_CAP) {
            let (item, citation) =
                item_from_symbol(settings, &symbol, Vec::new(), Vec::new(), excerpt_cap);
            consider_row(item, citation, priority, true);
        }

        // Documentation read for the candidate symbol: reuse the shared docs
        // admission pipeline, then require the section to mention both the
        // candidate and the original question content.
        if wants_docs(intent) {
            let doc_query = if content_terms.is_empty() {
                seed_symbol.name.to_string()
            } else {
                format!("{} {}", seed_symbol.name, content_terms.join(" "))
            };
            let proxy = new_evidence(&doc_query);
            let collected = collect_doc_candidates(settings, intent, &doc_query, &proxy);
            gaps.extend(collected.gaps);
            doc_branches.extend(collected.branches);
            for doc in collected.docs {
                if !doc_mentions_seed_and_question(&doc, &seed_symbol.name, content_terms) {
                    docs_filtered += 1;
                    continue;
                }
                if !seen_docs.insert((doc.file.clone(), doc.heading.clone())) {
                    continue;
                }
                docs.push((doc, priority_for_seed(seed_index)));
            }
        }

        // Follow-up explain query on the candidate symbol: one derived query
        // per round over the first seed (original content terms + symbol),
        // filtered hard by the same relevance predicate and bounded.
        if seed_index == 0 && intent != Intent::CallerSeeking {
            let follow_query = if content_terms.is_empty() {
                seed_symbol.name.to_string()
            } else {
                format!("{} {}", seed_symbol.name, content_terms.join(" "))
            };
            let follow_bundle = crate::explain::retrieval::retrieve_candidates(
                facade,
                settings,
                intent,
                &follow_query,
                EXPLAIN_LOOP_FOLLOWUP_LIMIT,
            );
            let followup_omitted = follow_bundle.investigation.omitted_candidates.len();
            if followup_omitted > 0 {
                gaps.push(Gap {
                    kind: "drilldown-followup-omitted".to_string(),
                    detail: format!("{followup_omitted} follow-up candidate(s) capped"),
                });
            }
            gaps.extend(follow_bundle.gaps.clone());
            doc_branches.extend(follow_bundle.doc_branches.clone());
            for (item, citation) in follow_bundle.rows {
                if followup_inspected >= EXPLAIN_LOOP_FOLLOWUP_LIMIT * 2 {
                    followup_capped += 1;
                    continue;
                }
                followup_inspected += 1;
                consider_row(item, citation, 2, false);
            }
            for doc in follow_bundle.docs {
                if !doc_mentions_seed_and_question(&doc, &seed_symbol.name, content_terms) {
                    docs_filtered += 1;
                    continue;
                }
                if !seen_docs.insert((doc.file.clone(), doc.heading.clone())) {
                    continue;
                }
                docs.push((doc, 2));
            }
        }
    }

    if followup_capped > 0 {
        gaps.push(Gap {
            kind: "drilldown-followup-capped".to_string(),
            detail: format!("{followup_capped} follow-up row(s) over cap"),
        });
    }
    if docs_filtered > 0 {
        gaps.push(Gap {
            kind: "drilldown-docs-filtered".to_string(),
            detail: format!("{docs_filtered} doc candidate(s) filtered"),
        });
    }
    if !rejected_counts.is_empty() {
        let detail = rejected_counts
            .iter()
            .map(|(reason, count)| format!("{count} {reason}"))
            .collect::<Vec<_>>()
            .join(", ");
        gaps.push(Gap {
            kind: "drilldown-filtered".to_string(),
            detail,
        });
    }

    // Deterministic relevance order, then pack under the per-round raw
    // retrieval character budget; every row that does not fit is named.
    rows.sort_by(|left, right| {
        (
            right.subject_matches,
            right.grounded_atoms,
            right.domain_witness,
            right.neighbor,
            right.origin_priority,
        )
            .cmp(&(
                left.subject_matches,
                left.grounded_atoms,
                left.domain_witness,
                left.neighbor,
                left.origin_priority,
            ))
    });
    let mut chars_used = 0usize;
    let mut kept_rows = Vec::new();
    for candidate in rows {
        let cost = row_cost(&candidate.item, &candidate.citation);
        if kept_rows.len() >= EXPLAIN_LOOP_ROUND_ROWS {
            omitted.push(omitted_candidate(&candidate.item, "round-row-cap"));
            continue;
        }
        if chars_used + cost > config.round_chars {
            omitted.push(omitted_candidate(&candidate.item, "round-budget"));
            continue;
        }
        chars_used += cost;
        kept_rows.push((candidate.item, candidate.citation));
    }
    docs.sort_by_key(|(doc, priority)| (*priority, doc.file.clone(), doc.heading.clone()));
    let mut kept_docs = Vec::new();
    let mut docs_omitted = 0usize;
    for (doc, _) in docs {
        let cost = doc.citation().chars().count() + doc.text.chars().count();
        if chars_used + cost > config.round_chars {
            docs_omitted += 1;
            continue;
        }
        chars_used += cost;
        kept_docs.push(doc);
    }
    if docs_omitted > 0 {
        gaps.push(Gap {
            kind: "drilldown-doc-cap".to_string(),
            detail: format!("{docs_omitted} doc candidate(s) over round budget"),
        });
    }
    RoundOutcome {
        rows: kept_rows,
        docs: kept_docs,
        doc_branches,
        doc_gaps,
        gaps,
        omitted,
        chars_used,
    }
}

fn priority_for_seed(seed_index: usize) -> u8 {
    seed_index.min(u8::MAX as usize) as u8
}

fn merge_gaps(bundle: &mut RetrievalBundle, gaps: Vec<Gap>) {
    for gap in gaps {
        if !bundle
            .gaps
            .iter()
            .any(|existing| existing.kind == gap.kind && existing.detail == gap.detail)
        {
            bundle.gaps.push(gap);
        }
    }
}

/// Augment one retrieval bundle with bounded deterministic drill-down
/// rounds. Inactive config leaves the bundle byte-identical and records no
/// loop report.
pub fn augment_bundle(
    facade: &IndexFacade,
    settings: &Settings,
    query: &str,
    intent: Intent,
    bundle: &mut RetrievalBundle,
    config: ExplainLoopConfig,
) {
    if !config.active() {
        return;
    }
    let content = crate::query::query_content(query);
    let focused = content.focused.clone();
    let content_terms = content.content_terms.clone();
    let shape = QueryShape::from_content(&content);
    let order_terms = super::evidence::order_terms(&focused);
    let mut report = LoopReport {
        decision: "stop".to_string(),
        reason: String::new(),
        max_rounds: config.max_rounds,
        rounds_used: 1,
        retrieval_limit: super::evidence::EXPLAIN_DEFAULT_LIMIT,
        round_chars: config.round_chars,
        chars_per_round: Vec::new(),
        seeds: Vec::new(),
        rows_added: 0,
        docs_added: 0,
    };
    let mut attempted: HashSet<u32> = HashSet::new();
    let mut round_number = 1usize;
    let fixed_route = bundle.head_complete
        || bundle.facts.list_only
        || bundle.card_text.is_some()
        || bundle.facts.card_text.is_some()
        || matches!(
            bundle.facts.scope.as_str(),
            "file" | "document" | "project" | "single-symbol"
        );
    // Wide first pass: inspect the wider candidate pool before the stopping
    // rule evaluates whether follow-up drilling is needed. Rows stay out of
    // the serving bundle until a drill round admits them through the hard
    // filter and budget, so a confident pool keeps its exact single-pass
    // membership while still being evaluated against the wide survey.
    let wide_survey: Option<RetrievalBundle> = if fixed_route {
        None
    } else {
        let wide_limit = config.retrieval_limit(super::evidence::EXPLAIN_DEFAULT_LIMIT);
        report.retrieval_limit = wide_limit;
        Some(crate::explain::retrieval::retrieve_candidates(
            facade, settings, intent, query, wide_limit,
        ))
    };
    loop {
        let facts = evaluate_facts(bundle, &shape, &order_terms);
        let decision = drill_decision(&facts);
        report.decision = match decision {
            DrillDecision::Drill(_) => "drill".to_string(),
            DrillDecision::Stop(_) => "stop".to_string(),
        };
        report.reason = match decision {
            DrillDecision::Drill(reason) | DrillDecision::Stop(reason) => reason.to_string(),
        };
        let DrillDecision::Drill(_) = decision else {
            break;
        };
        if round_number >= config.max_rounds {
            merge_gaps(
                bundle,
                vec![Gap {
                    kind: "drill-round-cap".to_string(),
                    detail: format!("{round_number} round(s) reached; remaining pool unexpanded"),
                }],
            );
            report.reason = "round-cap".to_string();
            break;
        }
        let Some(survey) = wide_survey.as_ref() else {
            report.reason = "fixed-route".to_string();
            break;
        };
        let seeds = select_seeds(survey, &shape, &order_terms, &attempted);
        if seeds.is_empty() {
            report.reason = "no-new-seed".to_string();
            break;
        }
        for seed in &seeds {
            attempted.insert(seed.symbol_id);
            if report.seeds.len() < EXPLAIN_LOOP_SEED_LIMIT * EXPLAIN_LOOP_MAX_ROUNDS {
                report
                    .seeds
                    .push(format!("{} :: {}", seed.file, seed.symbol));
            }
        }
        round_number += 1;
        report.rounds_used = round_number;
        let survey_rows = if round_number == 2 {
            survey.rows.as_slice()
        } else {
            &[]
        };
        let outcome = collect_round(
            facade,
            settings,
            &focused,
            &content_terms,
            intent,
            &seeds,
            survey_rows,
            bundle,
            config,
        );
        report.chars_per_round.push(outcome.chars_used);
        report.rows_added += outcome.rows.len();
        report.docs_added += outcome.docs.len();
        for (item, citation) in outcome.rows {
            bundle.rows.push((item, citation));
        }
        bundle.docs.extend(outcome.docs);
        bundle.doc_branches.extend(outcome.doc_branches);
        bundle.doc_gaps.extend(outcome.doc_gaps);
        merge_gaps(bundle, outcome.gaps);
        bundle
            .investigation
            .omitted_candidates
            .extend(outcome.omitted);
        if config.report_stopped {
            bundle.investigation.rounds.push(if round_number == 2 {
                "drilldown-neighborhood"
            } else {
                "drilldown-followup"
            });
        }
    }
    if config.report_stopped {
        bundle.investigation.loop_report = Some(report);
    }
}
