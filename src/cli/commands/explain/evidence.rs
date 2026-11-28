//! Evidence collection: intent-routed searches plus advisory judging.
//!
//! Deterministic recall serves every row; the judge only reorders.
//! Nothing is withheld on an uncalibrated signal — drops need a
//! calibration this command does not claim.

use crate::config::Settings;
use crate::decision::{
    AuthOutcome, Ladder, ModelRole, authorize_point, backend_for, build_excerpt, fingerprint_for,
    load_registry, recall_ctx, recall_pair, truncate_excerpt,
};
use crate::indexing::IndexFacade;
use crate::query::{
    Citation, Freshness, Gap, Intent, ambiguity_gap, build_card, capability_of_query,
    capability_table, classify_symbol, cite_row, live_bytes_for, render_card, significant_terms,
    steering_target, workspace_dir,
};

/// Default evidence items served per answer; `--limit` overrides.
pub const EXPLAIN_DEFAULT_LIMIT: usize = 8;
/// Hard ceiling on evidence items; cost, never quality.
pub const EXPLAIN_MAX_ITEMS: usize = 32;
/// Per-item prompt text cap; truncation is labelled, never silent.
pub const EXPLAIN_ITEM_CHARS: usize = 600;
/// Caller/callee names kept per single-symbol answer.
pub const EXPLAIN_EDGE_NAMES: usize = 5;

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
) -> (EvidenceItem, Citation, Vec<Gap>) {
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
        freshness,
        judge: None,
        domain: row_domain(&name, module, &doc),
        excerpt,
    };
    (item, citation, gaps)
}

/// Advisory judge over collected excerpts: reorders, never withholds.
fn judge_advisory(
    config: &Settings,
    state: &str,
    items: &mut [EvidenceItem],
) -> (usize, Vec<String>, String, bool) {
    let Some(judge) = backend_for(ModelRole::Decision, config) else {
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
    // Relevant first by mass, input order otherwise; every row serves.
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| rank_key(&items[b]).cmp(&rank_key(&items[a])));
    let mut reordered: Vec<EvidenceItem> = order.into_iter().map(|i| items[i].clone()).collect();
    items.swap_with_slice(&mut reordered);
    let rungs = items
        .iter()
        .filter_map(|item| item.judge.as_ref().map(|mark| mark.rung.clone()))
        .collect();
    (judged, rungs, auth_line, outcome.degraded)
}

/// Advisory rank: relevant outranks the rest by mass; ties keep order.
fn rank_key(item: &EvidenceItem) -> (u8, u32) {
    match &item.judge {
        Some(mark) if mark.label == "relevant" => (1, (mark.confidence * 1000.0) as u32),
        _ => (0, 0),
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
    // Judge only when rows exist; empty evidence abstains without dialing.
    let state = truncate_excerpt(query, excerpt_cap);
    let (judged, rungs, auth, degraded) =
        judge_advisory(config, &state, &mut evidence.items);
    evidence.judged = judged;
    evidence.rungs = rungs;
    evidence.auth = auth;
    evidence.degraded = degraded;
    let single = evidence.scope == "single-symbol" || evidence.items.len() == 1;
    evidence.scope = scope_of(intent, evidence.items.len(), single).to_string();
    evidence
}

/// Single-symbol intents: resolve structurally, list on ambiguity.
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
    let (item, citation, gaps) =
        item_from_symbol(config, symbol, callers, callees, excerpt_cap);
    evidence.citations.push(citation);
    evidence.gaps.extend(gaps);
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
            let (item, citation, gaps) =
                item_from_symbol(config, &caller, Vec::new(), Vec::new(), excerpt_cap);
            evidence.citations.push(citation);
            evidence.gaps.extend(gaps);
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
        let (item, citation, gaps) =
            item_from_symbol(config, candidate, Vec::new(), Vec::new(), excerpt_cap);
        evidence.citations.push(citation);
        evidence.gaps.extend(gaps);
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
fn collect_recall(
    facade: &IndexFacade,
    query: &str,
    limit: usize,
    excerpt_cap: usize,
    config: &Settings,
    evidence: &mut Evidence,
) {
    match facade.search_gated(query, limit, None, None, None) {
        Ok(rows) => {
            evidence.doctrine_abstained = rows.doctrine_abstained;
            evidence.doctrine_reasons = rows.doctrine_reasons.clone();
            let mut seen = std::collections::HashSet::new();
            for hit in rows.kept.into_iter().chain(rows.demoted).chain(rows.unjudged) {
                if !seen.insert(hit.symbol_id.value()) {
                    continue;
                }
                let (item, citation, gaps) = item_from_search(config, &hit, excerpt_cap);
                evidence.citations.push(citation);
                evidence.gaps.extend(gaps);
                evidence.items.push(item);
            }
            if !evidence.items.is_empty() {
                evidence.recall_rung = Some("lexical".to_string());
                evidence.answer_keys = evidence
                    .items
                    .iter()
                    .map(|item| item.symbol.clone())
                    .collect();
                return;
            }
        }
        Err(detail) => evidence.gaps.push(Gap {
            kind: "recall-degraded".to_string(),
            detail: format!("lexical recall unavailable: {detail}"),
        }),
    }
    match facade.semantic_search_docs_gated(query, limit, None, None) {
        Ok(rows) => {
            evidence.doctrine_abstained = rows.doctrine_abstained;
            evidence.doctrine_reasons = rows.doctrine_reasons.clone();
            let mut seen = std::collections::HashSet::new();
            for (symbol, _score) in rows.kept.into_iter().chain(rows.demoted).chain(rows.unjudged)
            {
                if !seen.insert(symbol.id.value()) {
                    continue;
                }
                let (item, citation, gaps) =
                    item_from_symbol(config, &symbol, Vec::new(), Vec::new(), excerpt_cap);
                evidence.citations.push(citation);
                evidence.gaps.extend(gaps);
                evidence.items.push(item);
            }
            if !evidence.items.is_empty() {
                evidence.recall_rung = Some("semantic".to_string());
                evidence.answer_keys = evidence
                    .items
                    .iter()
                    .map(|item| item.symbol.clone())
                    .collect();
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
) -> (EvidenceItem, Citation, Vec<Gap>) {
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
        freshness,
        judge: None,
        domain: row_domain(&hit.name, &hit.module_path, hit.doc_comment.as_deref().unwrap_or("")),
        excerpt,
    };
    (item, citation, gaps)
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
