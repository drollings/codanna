//! Evidence collection: intent-routed searches plus advisory judging.
//!
//! Deterministic recall serves every row; the judge only reorders.
//! Nothing is withheld on an uncalibrated signal — drops need a
//! calibration this command does not claim.

use crate::config::Settings;
use crate::decision::{
    AuthOutcome, Ladder, ModelRole, authorize_point, backend_for, build_excerpt,
    fingerprint_for, judge_choice_best, load_registry, recall_ctx, recall_pair, truncate_excerpt,
};
use crate::indexing::IndexFacade;
use crate::query::{
    Citation, Freshness, Gap, Intent, ambiguity_gap, build_card, capability_of_query,
    capability_table, classify_symbol, cite_row, is_path_query, live_bytes_for, render_card,
    significant_terms, steering_target, workspace_dir,
};

/// Default evidence items served per answer; `--limit` overrides.
pub const EXPLAIN_DEFAULT_LIMIT: usize = 8;
/// Hard ceiling on evidence items; cost, never quality.
pub const EXPLAIN_MAX_ITEMS: usize = 32;
/// Per-item prompt text cap; truncation is labelled, never silent.
pub const EXPLAIN_ITEM_CHARS: usize = 600;
/// Caller/callee names kept per single-symbol answer.
pub const EXPLAIN_EDGE_NAMES: usize = 5;
/// One-hop graph neighbors for recall rows: a mechanism answer needs a
/// method's callees, a type answer its members. Capped and keep-all.
pub const EXPLAIN_GRAPH_ROWS: usize = 4;
/// Seeds expanded per recall answer; near rows first.
pub const EXPLAIN_GRAPH_SEEDS: usize = 3;
/// Name-component supplement rows: whole-word query terms never match
/// camelCase names except through low-IDF ngram fragments, so component
/// matches drown. One indexed probe plus containment ranking recovers them.
pub const EXPLAIN_NAME_ROWS: usize = 4;
/// Subject terms probed for name-component matches.
pub const EXPLAIN_NAME_TERMS: usize = 4;

/// One judged row: what was shown plus why it ranks there.
#[derive(Debug, Clone)]
pub struct JudgeMark {
    /// `relevant`, `partial`, or `irrelevant`.
    pub label: String,
    /// Top-1 distribution mass: self-doubt display only.
    pub confidence: f32,
    /// How the row was judged: cache, judged, fallback, deterministic.
    pub rung: String,
}

/// One citable row of evidence.
#[derive(Debug, Clone)]
pub struct EvidenceItem {
    /// Workspace-relative file path.
    pub file: String,
    /// Symbol name.
    pub symbol: String,
    /// Stable symbol identity.
    pub symbol_id: u32,
    /// Symbol kind label.
    pub kind: String,
    /// Truncated signature.
    pub signature: String,
    /// Truncated doc head.
    pub doc: String,
    /// Caller names (single-symbol answers).
    pub callers: Vec<String>,
    /// Callee names (single-symbol answers).
    pub callees: Vec<String>,
    /// Per-row gaps (missing docstring, stale excerpt); travel with the row.
    pub gaps: Vec<Gap>,
    /// Verification against live bytes.
    pub freshness: Freshness,
    /// Advisory judge mark, if a backend is configured.
    pub judge: Option<JudgeMark>,
    /// Capability domain tag, when one matches.
    pub domain: Option<String>,
    /// Judge input built by the shared excerpt choke point.
    pub excerpt: String,
}

/// Collected evidence for one question.
#[derive(Debug, Clone)]
pub struct Evidence {
    /// Served items, advisory-relevant first, input order otherwise.
    pub items: Vec<EvidenceItem>,
    /// One citation per item, file plus symbol identity.
    pub citations: Vec<Citation>,
    /// Named reasons where evidence runs thin.
    pub gaps: Vec<Gap>,
    /// single-symbol, multi-symbol, project, or none.
    pub scope: String,
    /// Top query domain, or general.
    pub domain: String,
    /// Gated recall measured an empty strict set.
    pub doctrine_abstained: bool,
    /// Doctrine reasons, always measured.
    pub doctrine_reasons: Vec<String>,
    /// Rows offered to the judge.
    pub judged: usize,
    /// Per-row rung labels in served order.
    pub rungs: Vec<String>,
    /// Judge authority behind the marks.
    pub auth: String,
    /// Any rung fell back; order stays deterministic.
    pub degraded: bool,
    /// Ambiguity lists candidates instead of composing prose.
    pub list_only: bool,
    /// Rendered project card for orientation answers.
    pub card_text: Option<String>,
    /// Which recall rung served rows: lexical or semantic.
    pub recall_rung: Option<String>,
    /// Evidence keys the composed prose must cite.
    pub answer_keys: Vec<String>,
}

/// Routing scope from resolution shape, never a model verdict.
#[must_use]
pub fn scope_of(intent: Intent, items: usize, single: bool) -> &'static str {
    if intent == Intent::Orientation {
        return "project";
    }
    if items == 0 {
        return "none";
    }
    if single && items == 1 {
        return "single-symbol";
    }
    "multi-symbol"
}

/// Top capability domain for the question terms, or general.
#[must_use]
pub fn domain_of(terms: &[String]) -> String {
    let table = capability_table();
    capability_of_query(table, terms)
        .first()
        .map(|(id, _)| id.clone())
        .unwrap_or_else(|| "general".to_string())
}

/// Domain tag for one row, when its name, module, or doc matches.
fn row_domain(name: &str, module: &str, doc: &str) -> Option<String> {
    let table = capability_table();
    classify_symbol(table, name, module, doc)
        .first()
        .map(|(id, _)| id.clone())
}

/// Names of related symbols, capped for the prompt.
fn edge_names(symbols: Vec<crate::Symbol>) -> Vec<String> {
    let mut names: Vec<String> = symbols.into_iter().map(|s| s.name.to_string()).collect();
    names.sort();
    names.dedup();
    names.truncate(EXPLAIN_EDGE_NAMES);
    names
}

/// Build one item from a live symbol, verifying against disk.
fn item_from_symbol(
    config: &Settings,
    symbol: &crate::Symbol,
    callers: Vec<String>,
    callees: Vec<String>,
    excerpt_cap: usize,
) -> (EvidenceItem, Citation) {
    let file = symbol.file_path.to_string();
    let name = symbol.name.to_string();
    let id = symbol.id.value();
    let kind = format!("{:?}", symbol.kind);
    let module = symbol.module_path.as_deref().unwrap_or("");
    let signature = symbol.signature.as_deref().unwrap_or("").trim().to_string();
    let doc = symbol.doc_comment.as_deref().unwrap_or("").trim().to_string();
    let root = config.workspace_root.as_deref();
    let live = live_bytes_for(root, &file);
    // Stale rows keep their gaps; the citation only borrows trust.
    let (citation, gaps, freshness) = cite_row(
        &file,
        &name,
        id,
        &kind,
        symbol.signature.as_deref(),
        symbol.doc_comment.as_deref(),
        live.as_deref(),
    );
    let caller_refs: Vec<&str> = callers.iter().map(String::as_str).collect();
    let excerpt = build_excerpt(
        Some(&signature),
        Some(&doc),
        &caller_refs,
        &format!("{file} :: {name}"),
        excerpt_cap,
    );
    let item = EvidenceItem {
        file,
        symbol: name.clone(),
        symbol_id: id,
        kind,
        signature: truncate_excerpt(&signature, EXPLAIN_ITEM_CHARS),
        doc: truncate_excerpt(&doc, EXPLAIN_ITEM_CHARS),
        callers,
        callees,
        gaps,
        freshness,
        judge: None,
        domain: row_domain(&name, module, &doc),
        excerpt,
    };
    (item, citation)
}

/// Advisory judge over collected excerpts: reorders, never withholds.
fn judge_advisory(
    config: &Settings,
    state: &str,
    items: &mut [EvidenceItem],
) -> (usize, Vec<String>, String, bool) {
    // Master kill switch plus validity: a disabled or invalid gate
    // measures nothing and dials nothing. Marks stay per-row so the
    // deterministic path keeps honest rung attribution.
    let resolved = config.models.resolved(&config.decision, &config.semantic_search);
    if !resolved.decision.enabled || config.decision.validate().is_err() {
        for item in items.iter_mut() {
            item.judge = Some(JudgeMark {
                label: "unjudged".to_string(),
                confidence: 0.0,
                rung: "deterministic".to_string(),
            });
        }
        return (
            0,
            vec!["deterministic".to_string(); items.len()],
            "disabled: decision gate off".to_string(),
            false,
        );
    }
    let Some(judge) = backend_for(ModelRole::Decision, config) else {
        // No backend still marks every row: provenance stays per-row.
        for item in items.iter_mut() {
            item.judge = Some(JudgeMark {
                label: "unjudged".to_string(),
                confidence: 0.0,
                rung: "deterministic".to_string(),
            });
        }
        return (
            0,
            vec!["deterministic".to_string(); items.len()],
            "unconfigured: no decision backend".to_string(),
            false,
        );
    };
    let ladder = match Ladder::new() {
        Ok(ladder) => ladder,
        Err(detail) => {
            for item in items.iter_mut() {
                item.judge = Some(JudgeMark {
                    label: "unjudged".to_string(),
                    confidence: 0.0,
                    rung: "deterministic".to_string(),
                });
            }
            return (
                0,
                vec!["deterministic".to_string(); items.len()],
                format!("ladder unavailable: {detail}"),
                true,
            );
        }
    };
    let (model, endpoint) = recall_pair(config);
    let auth = authorize_point(
        load_registry(config).as_ref(),
        crate::decision::DecisionPoint::RecallRelevance,
        &fingerprint_for(&model),
    );
    let auth_line = match &auth {
        AuthOutcome::Authorized { .. } => "authorized (advisory: keep-all)".to_string(),
        AuthOutcome::Shadow { reason } => format!("shadow: {reason}"),
    };
    let excerpts: Vec<String> = items.iter().map(|item| item.excerpt.clone()).collect();
    let outcome = ladder.judge_rows(
        judge.as_backend(),
        &recall_ctx(&model, &endpoint, false),
        state,
        &excerpts,
    );
    let mut judged = 0usize;
    for (item, (verdict, rung)) in items
        .iter_mut()
        .zip(outcome.verdicts.iter().zip(outcome.rungs.iter()))
    {
        let rung_label = match rung {
            crate::decision::Rung::Rule => "rule",
            crate::decision::Rung::Cache => "cache",
            crate::decision::Rung::Judged => "judged",
            crate::decision::Rung::Fallback => "fallback",
        };
        if let Some(mark) = verdict {
            judged += 1;
            item.judge = Some(JudgeMark {
                label: mark.label.clone(),
                confidence: mark.confidence,
                rung: rung_label.to_string(),
            });
        } else {
            item.judge = Some(JudgeMark {
                label: "unjudged".to_string(),
                confidence: 0.0,
                rung: rung_label.to_string(),
            });
        }
    }
    // Advisory order applies here, after marks land: relevant first,
    // then contentful rows (bare names explain nothing), input order
    // within ties. Citations travel the same permutation as their rows.
    let rungs = items
        .iter()
        .filter_map(|item| item.judge.as_ref().map(|mark| mark.rung.clone()))
        .collect();
    (judged, rungs, auth_line, outcome.degraded)
}

/// Order rows and citations by one shared permutation, then trim both to
/// the serving limit. Row gaps travel inside their rows, so trimming
/// never orphans a citation or a gap.
pub fn order_and_trim(
    items: &mut Vec<EvidenceItem>,
    citations: &mut Vec<Citation>,
    limit: usize,
    terms: &[String],
) {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| rank_key(&items[b], terms).cmp(&rank_key(&items[a], terms)));
    let mut next_items = Vec::with_capacity(items.len());
    let mut next_cites = Vec::with_capacity(citations.len());
    for index in order {
        if let Some(item) = items.get(index) {
            next_items.push(item.clone());
        }
        if let Some(citation) = citations.get(index) {
            next_cites.push(citation.clone());
        }
    }
    *items = next_items;
    *citations = next_cites;
    items.truncate(limit.max(1));
    citations.truncate(limit.max(1));
}

/// Coverage atoms for advisory ordering: shared significant terms plus
/// the query's own case-carrying tokens. The gate keeps its filler-blind
/// floor; ordering may use finer atoms since it withholds nothing.
fn order_terms(query: &str) -> Vec<String> {
    let mut terms = significant_terms(query);
    for token in case_tokens(query) {
        let lower = token.to_lowercase();
        if !terms.contains(&lower) {
            terms.push(lower);
        }
    }
    terms
}

/// Original-case tokens carrying case information: CamelCase interiors,
/// acronyms, and short capitals (`Go`). Lowercase words never qualify;
/// each would outrank the name it came from.
fn case_tokens(query: &str) -> Vec<String> {
    query
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|piece| piece.len() >= 2 && *piece != piece.to_lowercase().as_str())
        .take(EXPLAIN_NAME_TERMS)
        .map(str::to_string)
        .collect()
}

/// Advisory rank: relevant outranks the rest; contentful outranks bare
/// names (a row with no signature or docstring explains nothing); wider
/// term coverage outranks single-term grounding; ties keep input order.
/// Confidence mass deliberately excluded: uncalibrated self-doubt must
/// not steer served order, only calibrated relevance earns the top key.
/// Never withholds: every row serves somewhere.
fn rank_key(item: &EvidenceItem, terms: &[String]) -> (u8, u8, usize) {
    let relevant = match &item.judge {
        Some(mark) if mark.label == "relevant" => 1,
        _ => 0,
    };
    let content = u8::from(!item.signature.is_empty() || !item.doc.is_empty());
    let hit = crate::query::GroundedHit {
        id: item.symbol_id.to_string(),
        name: item.symbol.clone(),
        content: item.signature.clone(),
        doc: item.doc.clone(),
        vector_score: None,
        edge_names: [item.callers.clone(), item.callees.clone()].concat(),
    };
    let coverage = crate::query::grounded_atoms(terms, &hit);
    (relevant, content, coverage)
}

/// Apply a caller-provided permutation to rows and their citations in
/// lockstep. The permutation must cover every index exactly once; the
/// caller verifies that (a broken permutation would orphan citations).
pub fn apply_permutation(
    items: &mut Vec<EvidenceItem>,
    citations: &mut Vec<Citation>,
    order: &[usize],
) {
    if order.len() != items.len() {
        return;
    }
    let mut next_items = Vec::with_capacity(items.len());
    let mut next_cites = Vec::with_capacity(citations.len());
    for index in order {
        if let Some(item) = items.get(*index) {
            next_items.push(item.clone());
        }
        if let Some(citation) = citations.get(*index) {
            next_cites.push(citation.clone());
        }
    }
    if next_items.len() == items.len() {
        *items = next_items;
        *citations = next_cites;
    }
}

/// Collect evidence for one classified question; read-only throughout.
pub fn collect(
    facade: &IndexFacade,
    config: &Settings,
    intent: Intent,
    query: &str,
    limit: usize,
) -> Evidence {
    let excerpt_cap = config.decision.max_excerpt_chars.max(1);
    let mut evidence = Evidence {
        items: Vec::new(),
        citations: Vec::new(),
        gaps: Vec::new(),
        scope: "none".to_string(),
        domain: domain_of(&significant_terms(query)),
        doctrine_abstained: false,
        doctrine_reasons: Vec::new(),
        judged: 0,
        rungs: Vec::new(),
        auth: "unconfigured: no decision backend".to_string(),
        degraded: false,
        list_only: false,
        card_text: None,
        recall_rung: None,
        answer_keys: Vec::new(),
    };
    match intent {
        Intent::Exact | Intent::Definition | Intent::CallerSeeking => {
            collect_resolved(facade, config, query, intent, limit, excerpt_cap, &mut evidence);
        }
        Intent::Orientation => collect_card(config, &mut evidence),
        Intent::Conceptual | Intent::Unknown => {
            collect_recall(facade, query, limit, excerpt_cap, config, &mut evidence);
        }
    }
    if evidence.items.is_empty() || intent == Intent::Orientation {
        evidence.scope = scope_of(intent, evidence.items.len(), false).to_string();
        return evidence;
    }
    // Recall rows gain one-hop Defines/Calls neighbors before judging, so
    // mechanism answers reach callees and type answers reach members that
    // share no query term. Capped, deduped, keep-all.
    let mut graph_ids = Vec::new();
    let mut name_ids = Vec::new();
    if evidence.recall_rung.is_some() {
        let mut seen: std::collections::HashSet<u32> =
            evidence.items.iter().map(|item| item.symbol_id).collect();
        // Bare names carry no edges; seed from contentful rows so the
        // expansion budget is spent where relations actually live.
        let seeds: Vec<EvidenceItem> = evidence
            .items
            .iter()
            .filter(|item| !item.signature.is_empty() || !item.doc.is_empty())
            .take(EXPLAIN_GRAPH_SEEDS)
            .cloned()
            .collect();
        let mut extra = Vec::new();
        graph_ids = expand_graph(facade, config, &seeds, &mut seen, excerpt_cap, &mut extra);
        for (item, citation) in extra {
            evidence.items.push(item);
            evidence.citations.push(citation);
        }
        // Name-component matches the BM25 order buries arrive the same way.
        let mut named = Vec::new();
        name_ids = supplement_names(
            facade,
            config,
            query,
            &mut seen,
            excerpt_cap,
            &mut named,
        );
        for (item, citation) in named {
            evidence.items.push(item);
            evidence.citations.push(citation);
        }
    }
    // Judge only when rows exist; empty evidence abstains without dialing.
    let state = truncate_excerpt(query, excerpt_cap);
    let (judged, _, auth, degraded) =
        judge_advisory(config, &state, &mut evidence.items);
    evidence.judged = judged;
    evidence.auth = auth;
    // Recall pools at depth; order and trim to the serving limit here so
    // relevant rows below the lexical cutoff still surface. Resolved arms
    // already cap, so the trim is a no-op for them.
    order_and_trim(
        &mut evidence.items,
        &mut evidence.citations,
        limit,
        &order_terms(query),
    );
    // Choice rerank over the served set: one bulk relative judgment,
    // winner floats first, everyone else keeps order. Advisory and
    // keep-all by construction; an unanswered choice changes nothing.
    // Applies to recall pools and ambiguity lists alike — choosing the
    // referent among same-named candidates is the disambiguation job.
    // (Chat rerank, if any, runs later in run() and verified-permutes.)
    let mut choice_winner: Option<u32> = None;
    if (evidence.recall_rung.is_some() || evidence.list_only) && evidence.items.len() > 1 {
        if let Some(backend) = backend_for(ModelRole::Decision, config) {
            let pool: Vec<String> = evidence
                .items
                .iter()
                .take(6)
                .map(|item| item.excerpt.clone())
                .collect();
            if let Some(position) = judge_choice_best(&backend, config, query, &pool) {
                choice_winner = evidence.items.get(position).map(|item| item.symbol_id);
            }
        }
    }
    // Graph, name, and choice rows keep their entry rung unless freshly
    // judged: the mark says how it ranked, the rung says how it arrived.
    // The choice winner floats first (everyone else keeps order); a
    // winner always has a mark, since judging precedes choosing.
    if let Some(winner) = choice_winner.and_then(|id| {
        evidence
            .items
            .iter()
            .position(|item| item.symbol_id == id)
    }) {
        if winner > 0 {
            let mut order: Vec<usize> = (0..evidence.items.len()).collect();
            order.remove(winner);
            order.insert(0, winner);
            apply_permutation(&mut evidence.items, &mut evidence.citations, &order);
        }
        if let Some(mark) = evidence.items[0].judge.as_mut() {
            mark.rung = "choice".to_string();
        }
    }
    if !graph_ids.is_empty() || !name_ids.is_empty() {
        for item in &mut evidence.items {
            let arrival = if graph_ids.contains(&item.symbol_id) {
                Some("graph")
            } else if name_ids.contains(&item.symbol_id) {
                Some("name")
            } else {
                None
            };
            if let (Some(rung), Some(mark)) = (arrival, &mut item.judge) {
                if matches!(mark.rung.as_str(), "fallback" | "unjudged" | "deterministic") {
                    mark.rung = rung.to_string();
                }
            }
        }
    }
    evidence.rungs = evidence
        .items
        .iter()
        .map(|item| {
            item.judge
                .as_ref()
                .map(|mark| mark.rung.clone())
                .unwrap_or_else(|| "deterministic".to_string())
        })
        .collect();
    if evidence.recall_rung.is_some() {
        evidence.answer_keys = evidence
            .items
            .iter()
            .map(|item| item.symbol.clone())
            .collect();
    }
    evidence.degraded = degraded;
    // Single-symbol scope is earned by resolution, never by row count:
    // one recall row is still a multi-candidate answer.
    // File scope names its own lane; every other arm resolves here, with
    // single-symbol earned by resolution and never by row count.
    let single = evidence.scope == "single-symbol";
    if evidence.scope != "file" {
        evidence.scope = scope_of(intent, evidence.items.len(), single).to_string();
    }
    evidence
}

/// One-hop Defines/Calls neighbors of seed rows. Fixed kind order and
/// id-sorted neighbors keep expansion deterministic; the pool stays
/// bounded and every arrival is labelled, never silently merged.
fn expand_graph(
    facade: &IndexFacade,
    config: &Settings,
    seeds: &[EvidenceItem],
    seen: &mut std::collections::HashSet<u32>,
    excerpt_cap: usize,
    rows: &mut Vec<(EvidenceItem, Citation)>,
) -> Vec<u32> {
    use crate::relationship::RelationKind;
    let mut added = Vec::new();
    for seed in seeds.iter().take(EXPLAIN_GRAPH_SEEDS) {
        let Some(id) = crate::SymbolId::new(seed.symbol_id) else {
            continue;
        };
        let deps = facade.get_dependencies(id);
        for kind in [RelationKind::Defines, RelationKind::Calls] {
            let mut neighbors = deps.get(&kind).cloned().unwrap_or_default();
            neighbors.sort_by_key(|symbol| symbol.id.value());
            for symbol in neighbors {
                if added.len() >= EXPLAIN_GRAPH_ROWS {
                    break;
                }
                if !seen.insert(symbol.id.value()) {
                    continue;
                }
                let (item, citation) =
                    item_from_symbol(config, &symbol, Vec::new(), Vec::new(), excerpt_cap);
                rows.push((item, citation));
                added.push(symbol.id.value());
            }
        }
    }
    added
}

/// File-shaped queries list the file's indexed members in file order.
/// Listing needs no judge; order stays the index's file order.
fn collect_file(
    facade: &IndexFacade,
    config: &Settings,
    path: &str,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
) {
    let Some(file_id) = facade.get_file_id_for_path(path) else {
        evidence.gaps.push(Gap {
            kind: "no-definition".to_string(),
            detail: format!("'{path}' is not an indexed file"),
        });
        return;
    };
    let mut members = facade.get_symbols_by_file(file_id);
    members.sort_by_key(|symbol| symbol.range.start_line);
    for symbol in members.into_iter().take(limit.max(1)) {
        let (item, citation) =
            item_from_symbol(config, &symbol, Vec::new(), Vec::new(), excerpt_cap);
        evidence.citations.push(citation);
        evidence.items.push(item);
    }
    if evidence.items.is_empty() {
        evidence.gaps.push(Gap {
            kind: "no-definition".to_string(),
            detail: format!("'{path}' has no indexed symbols"),
        });
        return;
    }
    evidence.answer_keys = evidence
        .items
        .iter()
        .map(|item| item.symbol.clone())
        .collect();
    evidence.auth = "file scope lists members; nothing judged".to_string();
    evidence.scope = "file".to_string();
}

/// Name-component matches the BM25 order buries: one indexed probe over
/// the subject terms, kept only when a row's name contains a term.
/// Ranked case-sensitive hit, then shorter (more specific) names, then
/// id — deterministic, no model, no second taxonomy.
/// Make the supplement helper reachable from integration tests.
pub fn supplement_names(
    facade: &IndexFacade,
    config: &Settings,
    query: &str,
    seen: &mut std::collections::HashSet<u32>,
    excerpt_cap: usize,
    rows: &mut Vec<(EvidenceItem, Citation)>,
) -> Vec<u32> {
    let terms: Vec<String> = significant_terms(query)
        .into_iter()
        .filter(|term| term.len() >= 3)
        .take(EXPLAIN_NAME_TERMS)
        .collect();
    if terms.is_empty() {
        return Vec::new();
    }
    // Original-case tokens earn the case-sensitive preference below.
    let cased = case_tokens(query);
    // Deep probe: component matches sink hundreds deep under dilution,
    // so the pool needs the full matching set, not the serving top-N.
    // Reads are indexed and local; only four rows ever serve.
    let probe = terms.join(" ");
    let hits = facade.search(&probe, 1000, None, None, None).unwrap_or_default();
    let mut ranked: Vec<&crate::storage::tantivy::SearchResult> = hits
        .iter()
        .filter(|hit| {
            let name = hit.name.to_lowercase();
            terms.iter().any(|term| name.contains(term.as_str()))
        })
        .collect();
    ranked.sort_by(|a, b| {
        let case_a = u8::from(cased.iter().any(|term| a.name.contains(term.as_str())));
        let case_b = u8::from(cased.iter().any(|term| b.name.contains(term.as_str())));
        case_b
            .cmp(&case_a)
            .then_with(|| a.name.len().cmp(&b.name.len()))
            .then_with(|| a.symbol_id.value().cmp(&b.symbol_id.value()))
    });
    let mut added = Vec::new();
    for hit in ranked {
        if added.len() >= EXPLAIN_NAME_ROWS {
            break;
        }
        if !seen.insert(hit.symbol_id.value()) {
            continue;
        }
        // The hit already carries signature, doc, and module identity.
        let (item, citation) = item_from_search(config, hit, excerpt_cap);
        rows.push((item, citation));
        added.push(hit.symbol_id.value());
    }
    added
}
fn collect_resolved(
    facade: &IndexFacade,
    config: &Settings,
    query: &str,
    intent: Intent,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
) {
    use crate::mcp::service::{SymbolResolution, resolve_symbol_or_id};
    let trimmed = query.trim();
    if let Some(rest) = trimmed.strip_prefix("symbol_id:") {
        match rest.trim().parse::<u32>() {
            Ok(id) => {
                match resolve_symbol_or_id(facade, Some(id), None) {
                    SymbolResolution::Resolved { symbol, .. } => {
                        collect_single(
                            facade,
                            config,
                            intent,
                            limit,
                            excerpt_cap,
                            evidence,
                            &symbol,
                        );
                    }
                    _ => evidence.gaps.push(Gap {
                        kind: "no-definition".to_string(),
                        detail: format!("symbol_id:{} resolves to no symbol", rest.trim()),
                    }),
                }
                return;
            }
            Err(_) => {
                evidence.gaps.push(Gap {
                    kind: "no-definition".to_string(),
                    detail: format!("{rest} is not a numeric symbol id"),
                });
                return;
            }
        }
    }
    // File-shaped queries list the file's indexed members in file order;
    // a path outside the index is a named gap, never a recall query.
    if is_path_query(query) {
        collect_file(facade, config, query.trim(), limit, excerpt_cap, evidence);
        return;
    }
    // Steering lowercases; the original-case token keeps its case, so
    // retrying it recovers `IndexFacade`-style names the steer misses.
    let mut attempts = Vec::new();
    if let Some(target) = steering_target(query) {
        if let Some(original) = original_case_token(query, &target) {
            if original != target {
                attempts.push(original);
            }
        }
        attempts.push(target);
    }
    if let Some(token) = single_identifier(query) {
        if !attempts.contains(&token) {
            attempts.push(token);
        }
    }
    let mut missed: Option<String> = None;
    for name in attempts {
        match resolve_symbol_or_id(facade, None, Some(name.clone())) {
            SymbolResolution::Resolved { symbol, .. } => {
                collect_single(
                    facade,
                    config,
                    intent,
                    limit,
                    excerpt_cap,
                    evidence,
                    &symbol,
                );
                return;
            }
            SymbolResolution::Ambiguous { candidates, .. } => {
                collect_ambiguous(limit, excerpt_cap, config, evidence, candidates);
                return;
            }
            SymbolResolution::NotFoundByName(missing) => missed = Some(missing),
            _ => {}
        }
    }
    if let Some(missing) = missed {
        evidence.gaps.push(Gap {
            kind: "no-definition".to_string(),
            detail: format!("'{missing}' matches no indexed symbol"),
        });
    }
    collect_recall(facade, query, limit, excerpt_cap, config, evidence);
}

/// One resolved symbol plus its edge names; caller-seeking appends callers.
fn collect_single(
    facade: &IndexFacade,
    config: &Settings,
    intent: Intent,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
    symbol: &crate::Symbol,
) {
    let id = symbol.id;
    let callers = edge_names(facade.get_calling_functions(id));
    let callees = edge_names(facade.get_called_functions(id));
    let (item, citation) = item_from_symbol(config, symbol, callers, callees, excerpt_cap);
    evidence.citations.push(citation);
    evidence.items.push(item);
    evidence.scope = "single-symbol".to_string();
    if intent == Intent::CallerSeeking {
        // Callers are the answer; the target rides first for context.
        for caller in facade.get_calling_functions(id) {
            if evidence.items.len() >= limit.max(1) {
                break;
            }
            if caller.id == symbol.id {
                continue;
            }
            let (item, citation) =
                item_from_symbol(config, &caller, Vec::new(), Vec::new(), excerpt_cap);
            evidence.citations.push(citation);
            evidence.items.push(item);
        }
    }
    evidence.answer_keys = vec![symbol.name.to_string()];
}

/// Ambiguity lists instead of guessing; prose would pick a winner.
fn collect_ambiguous(
    limit: usize,
    excerpt_cap: usize,
    config: &Settings,
    evidence: &mut Evidence,
    ambiguous: Vec<crate::Symbol>,
) {
    let mut candidates = ambiguous;
    candidates.sort_by_key(|s| s.id.value());
    candidates.truncate(limit.max(1));
    let names: Vec<String> = candidates.iter().map(|s| s.name.to_string()).collect();
    for candidate in &candidates {
        let (item, citation) =
            item_from_symbol(config, candidate, Vec::new(), Vec::new(), excerpt_cap);
        evidence.citations.push(citation);
        evidence.items.push(item);
    }
    if let Some(first) = names.first() {
        evidence.gaps.push(ambiguity_gap(first, &candidates));
    }
    evidence.list_only = true;
    evidence.answer_keys = names;
    evidence.scope = "multi-symbol".to_string();
}

/// Map a lowercased steering target back to the query's original case.
/// Tokens split on non-identifier chars; first case-insensitive hit wins.
fn original_case_token(query: &str, target: &str) -> Option<String> {
    query
        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':' || c == '.'))
        .find(|piece| !piece.is_empty() && piece.eq_ignore_ascii_case(target))
        .map(str::to_string)
}

/// Lone tokens name a symbol even when no signal word probed.
fn single_identifier(query: &str) -> Option<String> {
    let q = query.trim();
    if !q.contains(char::is_whitespace)
        && q.chars().all(|c| c.is_alphanumeric() || c == '_' || c == ':' || c == '.')
        && q.chars().any(|c| c.is_alphanumeric())
    {
        return Some(q.to_string());
    }
    None
}

/// Lexical ladder rung first (cheap), semantic only when it runs dry.
/// Queries run at recall depth (the pool the advisory order needs) while
/// callers trim to their serving limit after ordering.
fn collect_recall(
    facade: &IndexFacade,
    query: &str,
    limit: usize,
    excerpt_cap: usize,
    config: &Settings,
    evidence: &mut Evidence,
) {
    let depth = config.recall.max_candidates.max(limit).max(1);
    // Rows pool at depth; the shared order-and-trim in `collect` aligns
    // citations and cuts to the serving limit after advisory ordering.
    type Row = (EvidenceItem, Citation);
    let mut serve = |rows: Vec<Row>, rung: &str| {
        evidence.recall_rung = Some(rung.to_string());
        evidence.answer_keys = rows
            .iter()
            .map(|(item, _)| item.symbol.clone())
            .collect();
        for (item, citation) in rows {
            evidence.items.push(item);
            evidence.citations.push(citation);
        }
    };
    match facade.search_gated(query, depth, None, None, None) {
        Ok(rows) => {
            evidence.doctrine_abstained = rows.doctrine_abstained;
            evidence.doctrine_reasons = rows.doctrine_reasons.clone();
            let mut seen = std::collections::HashSet::new();
            let mut pooled: Vec<Row> = Vec::new();
            for hit in rows.kept.into_iter().chain(rows.demoted).chain(rows.unjudged) {
                if !seen.insert(hit.symbol_id.value()) {
                    continue;
                }
                pooled.push(item_from_search(config, &hit, excerpt_cap));
            }
            if !pooled.is_empty() {
                serve(pooled, "lexical");
                return;
            }
        }
        Err(detail) => evidence.gaps.push(Gap {
            kind: "recall-degraded".to_string(),
            detail: format!("lexical recall unavailable: {detail}"),
        }),
    }
    match facade.semantic_search_docs_gated(query, depth, None, None) {
        Ok(rows) => {
            evidence.doctrine_abstained = rows.doctrine_abstained;
            evidence.doctrine_reasons = rows.doctrine_reasons.clone();
            let mut seen = std::collections::HashSet::new();
            let mut pooled: Vec<Row> = Vec::new();
            for (symbol, _score) in rows.kept.into_iter().chain(rows.demoted).chain(rows.unjudged)
            {
                if !seen.insert(symbol.id.value()) {
                    continue;
                }
                pooled.push(item_from_symbol(
                    config,
                    &symbol,
                    Vec::new(),
                    Vec::new(),
                    excerpt_cap,
                ));
            }
            if !pooled.is_empty() {
                serve(pooled, "semantic");
            }
        }
        Err(detail) => evidence.gaps.push(Gap {
            kind: "recall-degraded".to_string(),
            detail: format!("semantic recall unavailable: {detail}"),
        }),
    }
}

/// One item from a lexical hit, verified against live bytes.
fn item_from_search(
    config: &Settings,
    hit: &crate::storage::tantivy::SearchResult,
    excerpt_cap: usize,
) -> (EvidenceItem, Citation) {
    let file = hit.file_path.clone();
    let kind = format!("{:?}", hit.kind);
    let root = config.workspace_root.as_deref();
    let live = live_bytes_for(root, &file);
    let (citation, gaps, freshness) = cite_row(
        &file,
        &hit.name,
        hit.symbol_id.value(),
        &kind,
        hit.signature.as_deref(),
        hit.doc_comment.as_deref(),
        live.as_deref(),
    );
    let excerpt = build_excerpt(
        hit.signature.as_deref(),
        hit.doc_comment.as_deref(),
        &[],
        &format!("{file} :: {}", hit.name),
        excerpt_cap,
    );
    let item = EvidenceItem {
        file,
        symbol: hit.name.clone(),
        symbol_id: hit.symbol_id.value(),
        kind,
        signature: truncate_excerpt(hit.signature.as_deref().unwrap_or(""), EXPLAIN_ITEM_CHARS),
        doc: truncate_excerpt(hit.doc_comment.as_deref().unwrap_or(""), EXPLAIN_ITEM_CHARS),
        callers: Vec::new(),
        callees: Vec::new(),
        gaps,
        freshness,
        judge: None,
        domain: row_domain(&hit.name, &hit.module_path, hit.doc_comment.as_deref().unwrap_or("")),
        excerpt,
    };
    (item, citation)
}

/// Orientation answers from the project card; code recall never runs.
fn collect_card(config: &Settings, evidence: &mut Evidence) {
    let root = workspace_dir(config.workspace_root.as_deref());
    let card = build_card(&root);
    evidence.gaps.extend(card.gaps.clone());
    evidence.domain = "general".to_string();
    evidence.answer_keys = vec![card.name.clone()];
    if card.freshness == Freshness::Stale {
        evidence.gaps.push(Gap {
            kind: "stale-excerpt".to_string(),
            detail: "project card differs from live files".to_string(),
        });
    }
    let (text, _) = render_card(&card);
    evidence.card_text = Some(text);
}
