//! Retrieval-only candidate assembly: shared owner for native and generic paths.
//!
//! Returns un-ordered, un-trimmed candidate rows/docs plus route facts and
//! raw retrieval gaps. Never judges, never interprets, never rescues, never
//! collapses/ranks/trims/chooses, never digests/synthesizes/renders, never
//! dials decisions/chat, never reads/writes caches. The generic engine owns
//! ordering, reconciliation, and policy; native `collect` composes this head
//! with its existing policy stages byte-identically.

use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::query::Intent;

use super::docs::DocSection;
use super::evidence::{
    EXPLAIN_GRAPH_ROWS, EXPLAIN_GRAPH_SEEDS, EXPLAIN_NAME_ROWS, EXPLAIN_RECALL_DEPTH, Evidence,
    EvidenceItem, collect_card, collect_docs, collect_file, collect_recall_with_depth,
    collect_resolved, collect_single, enrich_sources, expand_graph_with_caps, new_evidence,
    order_terms, probe_subject_target_with_gate, retain_grounded_appends, scope_of,
    supplement_names_with_cap, wants_docs,
};
use super::investigation::{self, Candidate, Investigation};
use crate::query::{Citation, Gap};

/// Route facts the engine and renderer need without re-collecting.
#[derive(Debug, Clone)]
pub struct RouteFacts {
    /// Serving scope label at retrieval time.
    pub scope: String,
    /// Top query domain, or general.
    pub domain: String,
    /// Which recall rung served rows, when recall ran.
    pub recall_rung: Option<String>,
    /// Recall leg audit, when recall ran.
    pub recall_audit: Option<crate::query::RecallAudit>,
    /// Evidence keys fixed by recall legs.
    pub answer_keys: Vec<String>,
    /// Ambiguity lists candidates instead of composing prose.
    pub list_only: bool,
    /// Rendered project card for orientation answers.
    pub card_text: Option<String>,
    /// Files the project card was built from.
    pub card_files: Vec<String>,
    /// Single-symbol resolution metadata.
    pub single_resolved: bool,
    /// Leg-measured grounding doctrine (recall legs only; serving never
    /// withholds rows on it, but substantiation vetoes narration on it
    /// exactly like the native tail).
    pub doctrine_abstained: bool,
    /// Doctrine refusal reasons, possibly empty.
    pub doctrine_reasons: Vec<String>,
}

/// Candidate bundle: rows, docs, card material, route facts, raw gaps.
///
/// Raw order is deterministic but not final; the engine owns reconciliation
/// and ranking. No policy has run on this bundle. Doc candidates ride
/// separately from other gaps so the native tail (which re-runs its own
/// gathering + clearing) and the adapter source (which serves them once)
/// each handle docs exactly once.
pub struct RetrievalBundle {
    /// Deterministic target probes and their independently verified links.
    pub investigation: Investigation,
    /// Candidate code rows with citations in lockstep.
    pub rows: Vec<(EvidenceItem, Citation)>,
    /// Candidate doc sections (pre-clearing, except head-complete paths).
    pub docs: Vec<DocSection>,
    /// Branch orientation for indexed doc candidates; empty for live grep.
    pub doc_branches: Vec<crate::documents::tree::DocBranchContext>,
    /// Doc-candidate gaps (e.g. grep caps).
    pub doc_gaps: Vec<Gap>,
    /// Card material for orientation answers.
    pub card_text: Option<String>,
    /// Card source files.
    pub card_files: Vec<String>,
    /// Route facts.
    pub facts: RouteFacts,
    /// Raw retrieval gaps (caps, misses, faults; not doc-candidate gaps).
    pub gaps: Vec<Gap>,
    /// Graph expansion arrivals (symbol ids).
    pub graph_ids: Vec<u32>,
    /// Name-supplement arrivals (symbol ids).
    pub name_ids: Vec<u32>,
    /// True when the head is the whole answer (project card or orientation
    /// docs path): no policy tail follows.
    pub head_complete: bool,
    /// Shared candidates are served once per bundle, not once per lookup:
    /// every planned lookup shares the same retrieval, so only the first
    /// lookup call carries records, docs, and gaps. Content is identical
    /// either way, so the claim winner cannot change the answer.
    pub(crate) served_claimed: std::sync::atomic::AtomicBool,
}

impl RetrievalBundle {
    /// Fresh copy with the served-once claim reset: each deterministic
    /// evaluation gets its own first-lookup claim over identical rows,
    /// so evaluating a pool never consumes the production serving claim.
    #[must_use]
    pub fn fresh_clone(&self) -> Self {
        Self {
            investigation: self.investigation.clone(),
            rows: self.rows.clone(),
            docs: self.docs.clone(),
            doc_branches: self.doc_branches.clone(),
            doc_gaps: self.doc_gaps.clone(),
            card_text: self.card_text.clone(),
            card_files: self.card_files.clone(),
            facts: self.facts.clone(),
            gaps: self.gaps.clone(),
            graph_ids: self.graph_ids.clone(),
            name_ids: self.name_ids.clone(),
            head_complete: self.head_complete,
            served_claimed: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

/// Explicit candidate budgets for retrieval assembly.
///
/// `Default` reproduces every historical cap and switch exactly, so the
/// default wrapper below is byte-identical to the pre-budget assembly.
/// Bounded follow-up probes pass smaller caps through the same owner
/// instead of recursing into full-depth retrieval with hidden fan-outs.
#[derive(Debug, Clone, Copy)]
pub struct CandidateBudgets {
    /// Per-probe recall depth cap (lexical and vector legs share it).
    pub recall_depth: usize,
    /// Maximum materialized rows in the returned bundle (`usize::MAX`
    /// for the default, never-binding cap).
    pub max_rows: usize,
    /// Graph-expansion seeds, near rows first.
    pub graph_seeds: usize,
    /// Graph-expansion rows.
    pub graph_rows: usize,
    /// Name-supplement rows.
    pub name_rows: usize,
    /// Maximum doc candidates carried in the bundle.
    pub doc_candidate_limit: usize,
    /// Whether graph expansion runs at all.
    pub enable_graph: bool,
    /// Whether the name supplement runs at all.
    pub enable_name: bool,
    /// Whether live doc collection runs at all.
    pub enable_docs: bool,
    /// Whether operation fan-out may run (still ANDed with config).
    pub enable_operation_fanout: bool,
    /// Whether targeted acquisition may run (still ANDed with config).
    pub enable_targeted: bool,
    /// Whether hybrid rescue may run (still ANDed with config).
    pub enable_hybrid_rescue: bool,
}

impl Default for CandidateBudgets {
    fn default() -> Self {
        Self {
            recall_depth: EXPLAIN_RECALL_DEPTH,
            max_rows: usize::MAX,
            graph_seeds: EXPLAIN_GRAPH_SEEDS,
            graph_rows: EXPLAIN_GRAPH_ROWS,
            name_rows: EXPLAIN_NAME_ROWS,
            doc_candidate_limit: usize::MAX,
            enable_graph: true,
            enable_name: true,
            enable_docs: true,
            enable_operation_fanout: true,
            enable_targeted: true,
            enable_hybrid_rescue: true,
        }
    }
}

impl CandidateBudgets {
    /// Small bounded probe budgets: explicit depth/row caps and no
    /// graph, name, fan-out, targeted, or hybrid recursion. Docs stay
    /// available unless the caller disables them.
    #[must_use]
    pub fn bounded_probe(recall_depth: usize, max_rows: usize) -> Self {
        Self {
            recall_depth: recall_depth.max(1),
            max_rows,
            graph_seeds: 0,
            graph_rows: 0,
            name_rows: 0,
            doc_candidate_limit: usize::MAX,
            enable_graph: false,
            enable_name: false,
            enable_docs: true,
            enable_operation_fanout: false,
            enable_targeted: false,
            enable_hybrid_rescue: false,
        }
    }

    /// Effective recall depth for one requested depth.
    #[must_use]
    pub fn depth_for(&self, requested: usize) -> usize {
        requested.min(self.recall_depth.max(1))
    }
}

/// Assemble retrieval-only candidates for one query with default budgets.
///
/// Shared by native `collect` (legacy composition) and the generic adapter
/// source. Read-only: index reads plus live-byte checks only.
pub fn retrieve_candidates(
    facade: &IndexFacade,
    config: &Settings,
    intent: Intent,
    query: &str,
    limit: usize,
) -> RetrievalBundle {
    retrieve_candidates_with_budgets(
        facade,
        config,
        intent,
        query,
        limit,
        CandidateBudgets::default(),
    )
}

/// Assemble retrieval-only candidates under explicit budgets.
///
/// Same owner, same collection order as [`retrieve_candidates`]; only
/// caps and lane switches differ. Cap hits are recorded as gaps, never
/// silent truncation.
pub fn retrieve_candidates_with_budgets(
    facade: &IndexFacade,
    config: &Settings,
    intent: Intent,
    query: &str,
    limit: usize,
    budgets: CandidateBudgets,
) -> RetrievalBundle {
    let excerpt_cap = config.models.decision.max_excerpt_chars.max(1);
    let mut evidence = new_evidence(query);
    let mut investigation = Investigation::default();
    let mut omitted_symbols = Vec::new();

    if super::evidence::collect_document_path(config, query, limit, &mut evidence) {
        let mut bundle = bundle_from_head_complete(&mut evidence, config, &budgets);
        bundle.investigation.rounds.push("document-path");
        return bundle;
    }
    // Long/instruction-like prefixes can hide a narrow final question, and
    // action frames dilute what was asked. Focus retrieval on the
    // query-content projection while leaving the caller's original query in
    // the rendered response, provenance, and gaps.
    let content =
        crate::query::query_content_with_gates(query, config.recall.focus_clause_interrogative);
    let query = content.focused.as_str();
    let mut evidence = new_evidence(query);

    // Overview/capability asks name no concrete code target; the project
    // card documents the tool in one call instead of returning symbol
    // noise. Gate off keeps single-pass recall byte-identical.
    let overview_ask_matched = if config.recall.overview_card_structural {
        let table = crate::query::capability_table();
        let witness_terms: Vec<String> = content
            .content_terms
            .iter()
            .filter(|term| !crate::explain::policy::is_overview_frame_term(term))
            .cloned()
            .collect();
        let capability_domains = crate::query::capability_of_query(table, &witness_terms)
            .into_iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>();
        let mut code_shaped_terms = crate::query::code_shaped_query_terms(query);
        if code_shaped_terms.is_empty() {
            for term in &witness_terms {
                let resolved = matches!(
                    crate::query::resolve::resolve_symbol_or_id(
                        facade,
                        &crate::query::resolve::SymbolTarget {
                            name: Some(term.clone()),
                            symbol_id: None,
                        },
                        None,
                    ),
                    crate::query::resolve::SymbolResolution::Resolved { .. }
                        | crate::query::resolve::SymbolResolution::Ambiguous { .. }
                );
                if resolved {
                    code_shaped_terms.push(term.clone());
                    break;
                }
            }
        }
        crate::explain::policy::gated_overview_ask_facts(
            true,
            &crate::explain::policy::OverviewFacts {
                content_terms: content.content_terms.clone(),
                capability_domains,
                code_shaped_terms,
            },
        )
    } else {
        crate::explain::policy::overview_ask(
            &content.content_terms,
            !crate::query::capability_of_query(
                crate::query::capability_table(),
                &content.content_terms,
            )
            .is_empty(),
        )
    };
    if config.recall.overview_card && overview_ask_matched {
        collect_card(config, &mut evidence);
        collect_docs(config, intent, query, &mut evidence);
        evidence.scope = "project".to_string();
        let mut bundle = bundle_from_head_complete(&mut evidence, config, &budgets);
        bundle.investigation.rounds.push("project-overview");
        return bundle;
    }

    let mentioned = investigation::collect_mentioned_targets(
        facade,
        config,
        intent,
        query,
        limit,
        excerpt_cap,
        &mut evidence,
        &mut investigation,
        &mut omitted_symbols,
    );
    if !mentioned && wants_docs(intent) {
        let root = crate::query::workspace_dir(config.workspace_root.as_deref());
        if let Some(facts) = super::project::cargo_features(
            &root,
            facade,
            query,
            config.recall.max_candidates.max(1),
        ) {
            evidence
                .card_files
                .push(super::project::CARGO_MANIFEST.to_string());
            evidence.card_text = Some(facts.summary);
            if let Some(source) = facts.source {
                collect_single(
                    facade,
                    config,
                    intent,
                    limit,
                    excerpt_cap,
                    &mut evidence,
                    &source,
                );
                enrich_sources(facade, config, &mut evidence.items, &order_terms(query));
            }
            evidence.scope = "project".to_string();
            return bundle_from_head_complete(&mut evidence, config, &budgets);
        }
        if let Some(summary) = super::project::build_or_test_layout(&root, query) {
            evidence.card_text = Some(summary);
            evidence.scope = "project".to_string();
            evidence.list_only = true;
            return bundle_from_head_complete(&mut evidence, config, &budgets);
        }
    }

    if !mentioned {
        match intent {
            Intent::Exact | Intent::Definition | Intent::CallerSeeking => {
                collect_resolved(
                    facade,
                    config,
                    query,
                    intent,
                    limit,
                    excerpt_cap,
                    &mut evidence,
                    &mut omitted_symbols,
                );
                for item in evidence.items.iter_mut() {
                    item.fused_standing = u16::MAX;
                }
            }
            Intent::Orientation => {
                collect_card(config, &mut evidence);
                let names_code = crate::query::task_shape_with(query, |term| {
                    match crate::query::resolve::resolve_symbol_or_id(
                        facade,
                        &crate::query::resolve::SymbolTarget {
                            name: Some(term.to_string()),
                            symbol_id: None,
                        },
                        None,
                    ) {
                        crate::query::resolve::SymbolResolution::Resolved { .. } => Some(1),
                        crate::query::resolve::SymbolResolution::Ambiguous {
                            candidates, ..
                        } => Some(candidates.len()),
                        _ => None,
                    }
                });
                let explicit_card_request = crate::query::is_explicit_overview_request(query);
                let orientation_facts = crate::explain::policy::OrientationFacts {
                    card_present: evidence.card_text.is_some(),
                    code_rows: evidence.items.len(),
                    code_subject: names_code,
                    explicit_card_request: config.recall.orientation_card_single_body
                        && explicit_card_request,
                };
                let fallback = if config.recall.orientation_fallback {
                    crate::explain::policy::gated_orientation_fallback(true, &orientation_facts)
                } else if config.recall.orientation_card_single_body {
                    crate::explain::policy::orientation_fallback_needed(&orientation_facts)
                } else {
                    names_code && evidence.items.is_empty()
                };
                if fallback {
                    collect_recall_with_depth(
                        facade,
                        query,
                        limit,
                        excerpt_cap,
                        config,
                        &mut evidence,
                        budgets.recall_depth,
                    );
                    retain_grounded_appends(&mut evidence, &order_terms(query));
                    // Keep the full recalled pool for the engine's rank/trim
                    // stage so card fallback rows are ordered by the shared
                    // rank policy and trimmed rows reach the omission ledger.
                }
                if config.recall.orientation_card_single_body {
                    let body_decision = crate::explain::policy::gated_orientation_body_decision(
                        true,
                        &crate::explain::policy::OrientationBodyFacts {
                            card_present: evidence.card_text.is_some(),
                            recall_rows: evidence.items.len(),
                            code_subject: names_code && !explicit_card_request,
                        },
                    );
                    if !body_decision.keep_card {
                        evidence.card_text = None;
                        evidence.card_files.clear();
                    }
                    if !body_decision.keep_rows {
                        evidence.items.clear();
                        evidence.citations.clear();
                    }
                }
            }
            Intent::Conceptual | Intent::Unknown => {
                let mut routed = false;
                if intent == Intent::Conceptual
                    && let Some(subject) = crate::query::mechanism_action_target(query)
                {
                    use crate::query::Subject;
                    match subject {
                        Subject::Exact(target) if crate::query::is_path_query(&target) => {
                            collect_file(
                                facade,
                                config,
                                &target,
                                limit,
                                excerpt_cap,
                                &mut evidence,
                            );
                            routed = true;
                        }
                        Subject::Exact(name) => {
                            if let Some(id) = probe_subject_target_with_gate(
                                facade,
                                std::slice::from_ref(&name),
                                limit,
                                config.recall.name_supplement_whole_token,
                            ) && let Some(symbol) = facade.get_symbol(crate::SymbolId(id))
                            {
                                collect_single(
                                    facade,
                                    config,
                                    intent,
                                    limit,
                                    excerpt_cap,
                                    &mut evidence,
                                    &symbol,
                                );
                                for item in evidence.items.iter_mut() {
                                    item.fused_standing = u16::MAX;
                                }
                                routed = true;
                            }
                        }
                        Subject::Descriptive(terms) => {
                            if let Some(id) = probe_subject_target_with_gate(
                                facade,
                                &terms,
                                limit,
                                config.recall.name_supplement_whole_token,
                            ) && let Some(symbol) = facade.get_symbol(crate::SymbolId(id))
                            {
                                collect_single(
                                    facade,
                                    config,
                                    intent,
                                    limit,
                                    excerpt_cap,
                                    &mut evidence,
                                    &symbol,
                                );
                                for item in evidence.items.iter_mut() {
                                    item.fused_standing = u16::MAX;
                                }
                                routed = true;
                            }
                        }
                        Subject::Unresolved => {}
                    }
                }
                if !routed {
                    let parsed = crate::query::interpret_structure(query);
                    // A single surviving term is not by itself a target:
                    // "what capabilities does this give me?" is not asking
                    // what a `capabilities` function does. Require an
                    // explicit "what does X ..." target frame before
                    // resolving a plain lowercase exact subject.
                    let exact_subject = match parsed.subject {
                        crate::query::Subject::Exact(name)
                            if query.to_lowercase().contains("what does")
                                && matches!(
                                    parsed.operation,
                                    crate::query::Operation::Unknown
                                        | crate::query::Operation::Explain
                                )
                                && crate::query::significant_terms(query).len() == 1 =>
                        {
                            Some(name)
                        }
                        _ => None,
                    };
                    if let Some(name) = exact_subject {
                        routed = investigation::collect_exact_subject(
                            facade,
                            config,
                            intent,
                            &name,
                            limit,
                            excerpt_cap,
                            &mut evidence,
                            &mut investigation,
                            &mut omitted_symbols,
                        );
                    }
                }
                if !routed {
                    collect_recall_with_depth(
                        facade,
                        query,
                        limit,
                        excerpt_cap,
                        config,
                        &mut evidence,
                        budgets.recall_depth,
                    );
                }
            }
        }
    }

    // File-scope outline questions walk the reconstructed syntax tree in
    // pre-order; ordinary file listings keep their definition-first order.
    if evidence.scope == "file" {
        super::syntax::reorder_file_outline(facade, config, query, &mut evidence);
    }

    // AST/containment navigation: a resolved container asked about its
    // members/outline gains bounded, verified child declarations. Cue-gated
    // so ordinary definition/mechanism queries keep their exact rows.
    if evidence.scope == "single-symbol" {
        super::syntax::expand_members(facade, config, query, limit, excerpt_cap, &mut evidence);
    }

    if intent == Intent::Orientation && !mentioned {
        collect_docs(config, intent, query, &mut evidence);
        evidence.scope =
            if config.recall.orientation_card_single_body && evidence.card_text.is_none() {
                scope_of(Intent::Unknown, evidence.items.len(), false).to_string()
            } else {
                scope_of(intent, evidence.items.len(), false).to_string()
            };
        return bundle_from_head_complete(&mut evidence, config, &budgets);
    }

    if evidence.recall_rung.is_some() {
        investigation.rounds.push("lexical-vector-recall");
    }
    investigation.targets =
        investigation::neighborhoods(facade, config, intent, excerpt_cap, &mut evidence);
    if !investigation.targets.is_empty() {
        investigation.rounds.push("indexed-neighborhood");
        if let [target] = investigation.targets.as_slice()
            && let Some(domain) = &target.domain
        {
            evidence.domain.clone_from(domain);
        }
    }

    // Recall rows gain one-hop neighbors plus name-component supplements.
    // Retrieval only: capped, deduped, keep-all. No judging, no rescue,
    // no collapse/rank/trim here; the engine owns those stages.
    let mut graph_ids = Vec::new();
    let mut name_ids = Vec::new();
    if evidence.recall_rung.is_some() {
        let mut seen: std::collections::HashSet<u32> =
            evidence.items.iter().map(|item| item.symbol_id).collect();
        let seeds: Vec<EvidenceItem> = evidence
            .items
            .iter()
            .filter(|item| !item.signature.is_empty() || !item.doc.is_empty())
            .take(budgets.graph_seeds)
            .cloned()
            .collect();
        let mut extra = Vec::new();
        graph_ids = if budgets.enable_graph {
            expand_graph_with_caps(
                facade,
                config,
                &seeds,
                &mut seen,
                excerpt_cap,
                &mut extra,
                budgets.graph_seeds,
                budgets.graph_rows,
            )
        } else {
            Vec::new()
        };
        if budgets.enable_graph && budgets.graph_rows > 0 && graph_ids.len() >= budgets.graph_rows {
            evidence.gaps.push(Gap {
                kind: "recall-capped".to_string(),
                detail: format!(
                    "graph expansion reached {} rows; served lower bound, remainder unknown",
                    budgets.graph_rows
                ),
            });
        }
        let seed_best = seeds
            .iter()
            .map(|seed| seed.fused_standing)
            .max()
            .unwrap_or(0);
        for (mut item, citation) in extra {
            item.fused_standing = seed_best;
            evidence.items.push(item);
            evidence.citations.push(citation);
        }
        let mut named = Vec::new();
        // Caller asks supplement by target terms only: the frame verb
        // (`uses`/`calls`) would otherwise name-match same-named symbols
        // the question never asked about.
        let supplement_query: String = if intent == Intent::CallerSeeking {
            match crate::query::interpret_structure(query).subject {
                crate::query::Subject::Descriptive(terms) => terms.join(" "),
                _ => query.to_string(),
            }
        } else {
            query.to_string()
        };
        name_ids = if budgets.enable_name {
            supplement_names_with_cap(
                facade,
                config,
                &supplement_query,
                &evidence.followup_terms,
                &mut seen,
                excerpt_cap,
                &mut named,
                budgets.name_rows,
            )
        } else {
            Vec::new()
        };
        if budgets.enable_name && budgets.name_rows > 0 && name_ids.len() >= budgets.name_rows {
            evidence.gaps.push(Gap {
                kind: "recall-capped".to_string(),
                detail: format!(
                    "name supplement reached {} rows; served lower bound, remainder unknown",
                    budgets.name_rows
                ),
            });
        }
        for (mut item, citation) in named {
            item.fused_standing = u16::MAX;
            evidence.items.push(item);
            evidence.citations.push(citation);
        }
    }

    // Doc candidates ride with the bundle for the adapter source; the
    // native tail re-runs its own gathering plus post-judgment clearing,
    // and the generic arbitration policy clears post-judgment. No clearing
    // runs here.
    let doc_candidates_result = if budgets.enable_docs {
        super::evidence::collect_doc_candidates(config, intent, query, &evidence)
    } else {
        super::evidence::DocCandidateCollection::default()
    };
    let mut doc_candidates = doc_candidates_result.docs;
    let mut doc_candidate_gaps = doc_candidates_result.gaps;
    let mut doc_branches = doc_candidates_result.branches;
    if doc_candidates.len() > budgets.doc_candidate_limit {
        let total = doc_candidates.len();
        doc_candidates.truncate(budgets.doc_candidate_limit);
        doc_candidate_gaps.push(Gap {
            kind: "recall-capped".to_string(),
            detail: format!(
                "doc candidate budget capped sections at {} of {total}; remainder held back",
                budgets.doc_candidate_limit
            ),
        });
    }
    if !doc_candidates.is_empty() {
        investigation.rounds.push("live-document-sections");
        investigation
            .document_candidates
            .clone_from(&doc_candidates);
        investigation.document_branches.clone_from(&doc_branches);
    }
    if investigation.targets.is_empty() && evidence.scope != "file" {
        investigation::follow_document_links(
            facade,
            config,
            query,
            &doc_candidates,
            excerpt_cap,
            &mut evidence,
            &mut investigation,
        );
    }
    // Capability-tree lane (gate off by default): one read-only snapshot
    // BFS over the synced tree, projecting only live-verified rows and
    // sections through the shared admission owners. Gate-off and fixed
    // routes skip it entirely, leaving the bundle untouched.
    if config.recall.capability_tree
        && budgets.enable_docs
        && !evidence.list_only
        && evidence.card_text.is_none()
        && !matches!(
            evidence.scope.as_str(),
            "file" | "document" | "project" | "single-symbol"
        )
    {
        let lane = super::evidence::collect_capability_tree_candidates(
            facade, config, intent, query, limit,
        );
        let existing_ids: std::collections::HashSet<u32> =
            evidence.items.iter().map(|item| item.symbol_id).collect();
        let mut added = false;
        for (item, citation) in lane.rows {
            if !existing_ids.contains(&item.symbol_id) {
                evidence.items.push(item);
                evidence.citations.push(citation);
                added = true;
            }
        }
        let existing_docs: std::collections::HashSet<String> = doc_candidates
            .iter()
            .map(|doc| doc.identity_key())
            .collect();
        for doc in lane.docs {
            if !existing_docs.contains(&doc.identity_key()) {
                doc_candidates.push(doc);
                added = true;
            }
        }
        doc_branches.extend(lane.branches);
        evidence.gaps.extend(lane.gaps);
        if added {
            investigation.rounds.push("capability-tree");
            investigation
                .document_candidates
                .clone_from(&doc_candidates);
            investigation.document_branches.clone_from(&doc_branches);
        }
    }
    // Optional thin-pool rescues, in order: targeted acquisition for
    // eligible conceptual/unknown pools, then hybrid seed rescue when
    // still thin. Both append live-verified rows only.
    if config.recall.operation_fanout && budgets.enable_operation_fanout {
        let operation = crate::query::interpret_structure(query).operation;
        let seeds: Vec<EvidenceItem> = evidence.items.clone();
        super::evidence::collect_operation_fanout(
            facade,
            config,
            operation,
            intent,
            query,
            excerpt_cap,
            &seeds,
            &mut evidence,
            &mut investigation,
        );
    }
    let contentful_rows = evidence
        .items
        .iter()
        .filter(|item| !item.signature.is_empty() || !item.doc.is_empty())
        .count();
    if config.recall.targeted_acquisition && budgets.enable_targeted && contentful_rows == 0 {
        super::evidence::probe_targeted_acquisition(
            facade,
            config,
            intent,
            query,
            limit,
            excerpt_cap,
            &mut evidence,
            &mut investigation,
        );
    }
    if config.recall.hybrid_rescue && budgets.enable_hybrid_rescue && evidence.items.len() < 2 {
        if let Ok(hits) = facade.search_hybrid(query, 3, None, None, None) {
            let existing: std::collections::HashSet<u32> =
                evidence.items.iter().map(|item| item.symbol_id).collect();
            for hit in hits {
                if existing.contains(&hit.symbol_id.value()) {
                    continue;
                }
                if let Some(symbol) = facade.get_symbol(hit.symbol_id) {
                    let before = evidence.items.len();
                    collect_single(
                        facade,
                        config,
                        intent,
                        limit,
                        excerpt_cap,
                        &mut evidence,
                        &symbol,
                    );
                    for item in evidence.items.iter_mut().skip(before) {
                        item.fused_standing = u16::MAX;
                    }
                }
            }
        }
    }
    // Unanswerable serving cap, applied pre-synthesis on the retrieval
    // pool so served rows and citations stay in lockstep: relevant is
    // proxied by any subject-matching row (judge labels do not exist
    // yet at this stage).
    if config.recall.unanswerable_cap {
        let shape = super::rank::QueryShape::from_query(query, &order_terms(query))
            .with_is_test_attribution(config.recall.is_test_attribution);
        let relevant_proxy = evidence.items.iter().any(|item| {
            let tokens = crate::query::text_token_forms(&item.symbol);
            shape
                .subject_terms
                .iter()
                .any(|term| crate::query::whole_token_match(term, &tokens))
                || item
                    .judge
                    .as_ref()
                    .is_some_and(|mark| mark.label == "relevant")
        });
        let facts = crate::explain::policy::UnanswerableFacts {
            served_rows: evidence.items.len(),
            relevant: usize::from(relevant_proxy),
            docs_present: !evidence.docs.is_empty() || !doc_candidates.is_empty(),
        };
        let decision = crate::explain::policy::gated_unanswerable_cap(true, &facts);
        if let Some(envelope) = decision.envelope {
            let total = evidence.items.len();
            evidence.items.truncate(decision.served);
            evidence.citations.truncate(decision.served);
            evidence.gaps.push(Gap {
                kind: envelope.to_string(),
                detail: format!(
                    "serving {} of {total} rows; no subject-matching row or docs substantiate more",
                    decision.served
                ),
            });
        }
    }
    // Unresolved-subject and false-premise admission gates. Both cap only
    // the lead prefix and name exact counts, keep items/citations in
    // lockstep, and never touch fixed routes, lists, or qualified docs.
    let fixed_route = matches!(
        evidence.scope.as_str(),
        "file" | "document" | "project" | "single-symbol"
    ) || evidence.card_text.is_some();
    let doc_terms = super::docs::required_terms(query);
    let qualified_docs_present = doc_candidates
        .iter()
        .chain(evidence.docs.iter())
        .any(|doc| super::docs::qualifies(doc, &doc_terms));
    if config.recall.absent_subject_admission {
        let exact_unresolved_reference = evidence
            .gaps
            .iter()
            .any(|gap| gap.kind == "unresolved-reference" || gap.kind == "no-definition");
        let shape = super::rank::QueryShape::from_query(query, &order_terms(query))
            .with_is_test_attribution(config.recall.is_test_attribution);
        let subject_witness_rows = evidence
            .items
            .iter()
            .filter(|item| super::rank::task_value_features(item, &shape).subject_matches > 0)
            .count();
        let facts = crate::explain::policy::AbsentSubjectFacts {
            exact_unresolved_reference,
            subject_witness_rows,
            qualified_docs_present,
            fixed_route,
            list_only: evidence.list_only,
        };
        let decision = crate::explain::policy::gated_absent_subject_decision(true, &facts);
        if let (Some(limit), Some(envelope)) = (decision.cap, decision.envelope)
            && evidence.items.len() > limit
        {
            let total = evidence.items.len();
            evidence.items.truncate(limit);
            evidence.citations.truncate(limit);
            evidence.gaps.push(Gap {
                kind: envelope.to_string(),
                detail: format!(
                    "serving {limit} of {total} rows; unresolved reference has no subject-matching witness or qualified documentation"
                ),
            });
        }
    }
    if config.recall.premise_admission {
        let content =
            crate::query::query_content_with_gates(query, config.recall.focus_clause_interrogative);
        let terms = order_terms(query);
        let max_row_content_coverage = evidence
            .items
            .iter()
            .map(|item| super::evidence::coverage_of(item, &terms))
            .max()
            .unwrap_or(0);
        let entity_terms =
            crate::explain::policy::named_entity_terms(query, &content.content_terms);
        let facts = crate::explain::policy::PremiseFacts {
            content_terms: content.content_terms.clone(),
            max_row_content_coverage,
            qualified_docs_present,
            operation: crate::query::interpret_structure(query).operation,
            fixed_route,
            named_entity_terms: entity_terms.clone(),
        };
        if crate::explain::policy::gated_premise_unavailable(true, &facts) {
            let limit = crate::explain::policy::ABSENT_SUBJECT_SERVING_CAP;
            let total = evidence.items.len();
            if total > limit {
                evidence.items.truncate(limit);
                evidence.citations.truncate(limit);
            }
            evidence.gaps.push(Gap {
                kind: "premise-unavailable".to_string(),
                detail: format!(
                    "serving {} of {total} rows; no served row or qualified documentation grounds the named entity/technology premise ({})",
                    total.min(limit),
                    entity_terms.join(", ")
                ),
            });
        }
    }
    let served_ids: std::collections::HashSet<u32> =
        evidence.items.iter().map(|item| item.symbol_id).collect();
    let mut seen_omitted = std::collections::HashSet::new();
    let omitted_candidates = omitted_symbols
        .into_iter()
        .filter(|symbol| {
            !served_ids.contains(&symbol.id.value()) && seen_omitted.insert(symbol.id.value())
        })
        .map(|symbol| {
            Candidate::from_symbol(
                &symbol,
                "acquisition-cap",
                "serving-cap-before-live-verification",
            )
        })
        .collect::<Vec<_>>();
    if evidence.scope == "single-symbol"
        && evidence.items.len() == 1
        && investigation.symbol_context.is_none()
        && let Some(symbol) = facade.get_symbol(crate::SymbolId(evidence.items[0].symbol_id))
    {
        investigation.symbol_context = Some(crate::retrieve::full_symbol_context(facade, &symbol));
    }
    apply_row_cap(&mut evidence, budgets.max_rows);
    let mut bundle = bundle_from(&mut evidence, config, graph_ids, name_ids);
    bundle.investigation = investigation;
    bundle
        .investigation
        .omitted_candidates
        .extend(omitted_candidates);
    bundle.docs = doc_candidates;
    bundle.doc_branches = doc_branches;
    bundle.doc_gaps = doc_candidate_gaps;
    bundle
}

/// Truncate materialized rows to the budget cap, naming the holdback.
fn apply_row_cap(evidence: &mut Evidence, max_rows: usize) {
    if evidence.items.len() > max_rows {
        let total = evidence.items.len();
        evidence.items.truncate(max_rows);
        evidence.citations.truncate(max_rows);
        evidence.gaps.push(Gap {
            kind: "recall-capped".to_string(),
            detail: format!(
                "candidate budget capped rows at {max_rows} of {total}; remainder held back"
            ),
        });
    }
}

fn bundle_from_head_complete(
    evidence: &mut Evidence,
    config: &Settings,
    budgets: &CandidateBudgets,
) -> RetrievalBundle {
    apply_row_cap(evidence, budgets.max_rows);
    let mut bundle = bundle_from(evidence, config, Vec::new(), Vec::new());
    bundle.head_complete = true;
    bundle
}

fn bundle_from(
    evidence: &mut Evidence,
    config: &Settings,
    graph_ids: Vec<u32>,
    name_ids: Vec<u32>,
) -> RetrievalBundle {
    let mut rows: Vec<(EvidenceItem, Citation)> = std::mem::take(&mut evidence.items)
        .into_iter()
        .zip(std::mem::take(&mut evidence.citations))
        .collect();
    if config.recall.per_file_cap && rows.len() > 1 {
        let files: Vec<&str> = rows.iter().map(|(item, _)| item.file.as_str()).collect();
        let kept = crate::explain::policy::per_file_cap_indices(&files);
        if kept.len() < rows.len() {
            let total = rows.len();
            let kept_set: std::collections::HashSet<usize> = kept.iter().copied().collect();
            let kept_rows: Vec<(EvidenceItem, Citation)> = rows
                .into_iter()
                .enumerate()
                .filter(|(index, _)| kept_set.contains(index))
                .map(|(_, row)| row)
                .collect();
            evidence.gaps.push(Gap {
                kind: "per-file-cap".to_string(),
                detail: format!(
                    "serving capped at 20% of rows per file; {} of {total} rows held back",
                    total - kept_rows.len()
                ),
            });
            rows = kept_rows;
        }
    }
    let single_resolved = evidence.scope == "single-symbol";
    let doc_branches = std::mem::take(&mut evidence.doc_branches);
    RetrievalBundle {
        investigation: Investigation {
            document_branches: doc_branches.clone(),
            ..Default::default()
        },
        rows,
        docs: std::mem::take(&mut evidence.docs),
        doc_branches,
        doc_gaps: Vec::new(),
        card_text: evidence.card_text.clone(),
        card_files: std::mem::take(&mut evidence.card_files),
        facts: RouteFacts {
            scope: std::mem::take(&mut evidence.scope),
            domain: std::mem::take(&mut evidence.domain),
            recall_rung: evidence.recall_rung.clone(),
            recall_audit: evidence.recall_audit.clone(),
            answer_keys: std::mem::take(&mut evidence.answer_keys),
            list_only: evidence.list_only,
            card_text: evidence.card_text.clone(),
            card_files: evidence.card_files.clone(),
            single_resolved,
            doctrine_abstained: evidence.doctrine_abstained,
            doctrine_reasons: evidence.doctrine_reasons.clone(),
        },
        gaps: std::mem::take(&mut evidence.gaps),
        graph_ids,
        name_ids,
        head_complete: false,
        served_claimed: std::sync::atomic::AtomicBool::new(false),
    }
}
