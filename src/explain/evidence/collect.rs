//! Evidence collection: resolved targets, name supplement, graph expansion.

use super::*;

/// File-shaped queries list the file's indexed members in file order.
/// Listing needs no judge; order stays the index's file order.
pub(crate) fn collect_file(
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
    // A file's API is its definitions; fields, parameters, and locals
    // describe those definitions. Listing in file order alone fills the
    // budget with the first struct's members and hides every function
    // below them, so definitions lead and the rest follow in file order.
    members.sort_by_key(|symbol| u8::from(!is_definition_kind(&format!("{:?}", symbol.kind))));
    let total = members.len();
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
    evidence.auth = FILE_SCOPE_AUTH.to_string();
    evidence.scope = "file".to_string();
    if total > evidence.items.len() {
        evidence.gaps.push(Gap {
            kind: crate::query::GAP_TRUNCATED.to_string(),
            detail: format!(
                "showing {} of {total} symbols in {path}; re-run with --limit {total} for the rest",
                evidence.items.len()
            ),
        });
    }
}

/// Supplement tiebreak weight: type-defining kinds outrank the rest;
/// parameters, fields, and variables sink. Reuses the existing kind
/// vocabulary; ordered after coverage and file-penalty, before length.
/// Make the rank reachable from integration tests.
pub fn supplement_kind_rank(kind: &str) -> u8 {
    match kind {
        "Struct" | "Enum" | "Trait" | "Function" => 0,
        "Parameter" | "Field" | "Variable" => 2,
        _ => 1,
    }
}

/// Count terms grounded in a row name: legacy substring matching when the
/// whole-token gate is off, shared vocabulary forms when it is on.
pub(crate) fn covered_term_count(terms: &[String], name: &str, whole_token: bool) -> usize {
    if whole_token {
        // Whole tokens from the shared tokenizer; only the query term is
        // stem-expanded, so `builder` never matches `build` while
        // `configuration` still reaches `load_config` through `config`.
        let tokens: std::collections::HashSet<String> =
            crate::query::tokens_with_camel_subtokens(name)
                .into_iter()
                .collect();
        terms
            .iter()
            .filter(|term| crate::query::term_grounded_in_forms(term, &tokens))
            .count()
    } else {
        let lower = name.to_lowercase();
        terms
            .iter()
            .filter(|term| lower.contains(term.to_lowercase().as_str()))
            .count()
    }
}

fn name_covers_all_terms(terms: &[String], name: &str, whole_token: bool) -> bool {
    covered_term_count(terms, name, whole_token) == terms.len()
}

/// Bounded descriptive-subject probe: one candidate lookup, exact identity.
/// Returns the symbol id when a single gated hit covers the descriptive
/// terms; ambiguous (two ids sharing a display name), missing, or unresolved
/// subjects return `None` with no graph walk. Existing caps only.
#[must_use]
pub fn probe_subject_target(facade: &IndexFacade, terms: &[String], depth: usize) -> Option<u32> {
    probe_subject_target_with_gate(facade, terms, depth, false)
}

/// Subject probe with explicit whole-token name matching gate.
#[must_use]
pub fn probe_subject_target_with_gate(
    facade: &IndexFacade,
    terms: &[String],
    depth: usize,
    whole_token: bool,
) -> Option<u32> {
    if terms.is_empty() {
        return None;
    }
    let query = terms.join(" ");
    let rows = facade
        .search_gated(&query, depth.clamp(1, 10), None, None, None)
        .ok()?;
    let hits: Vec<&crate::storage::tantivy::SearchResult> = rows
        .kept
        .iter()
        .chain(rows.demoted.iter())
        .chain(rows.unjudged.iter())
        .collect();
    if hits.is_empty() {
        return None;
    }
    // Exact identity only: a hit must cover every term in its name; two ids
    // sharing a display name never resolve to a convenient pick.
    let mut candidates = Vec::new();
    for hit in hits {
        if name_covers_all_terms(terms, &hit.name, whole_token) {
            candidates.push(hit.symbol_id.value());
        }
    }
    candidates.sort_unstable();
    candidates.dedup();
    if candidates.len() == 1 {
        return Some(candidates[0]);
    }
    None
}

/// Bounded descriptive-caller probe: resolve a whole behavioral subject to
/// one callee, then prove an incoming Calls edge with a live call site.
/// A term may be covered by the candidate's own name or by the name of a
/// caller whose call line is verified against current bytes. Exactly one
/// qualified candidate wins; ambiguity, a missing caller, or an unverified
/// call site returns `None` and no graph walk.
#[must_use]
pub fn probe_caller_target(
    facade: &IndexFacade,
    config: &Settings,
    terms: &[String],
    depth: usize,
) -> Option<u32> {
    if terms.is_empty() {
        return None;
    }
    let query = terms.join(" ");
    let rows = facade
        .search_gated(&query, depth.clamp(5, 20), None, None, None)
        .ok()?;
    let mut ids: Vec<u32> = rows
        .kept
        .iter()
        .chain(rows.demoted.iter())
        .chain(rows.unjudged.iter())
        .map(|hit| hit.symbol_id.value())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let root = config.workspace_root.as_deref();
    let mut qualified = Vec::new();
    for id in ids.into_iter().take(24) {
        let Some(symbol) = facade.get_symbol(crate::SymbolId(id)) else {
            continue;
        };
        let kind = format!("{:?}", symbol.kind);
        if !matches!(kind.as_str(), "Function" | "Method") {
            continue;
        }
        let name = symbol.name.to_string();
        let file = symbol.file_path.to_string();
        if path_penalty_with_attribution(
            &file,
            &name,
            symbol.is_test,
            config.recall.is_test_attribution,
        ) > 0
        {
            continue;
        }
        // Source-verified incoming calls only: the call line must still
        // read as `callee(` in the live file.
        let sites = call_sites(
            facade,
            root,
            symbol.id,
            &name,
            EXPLAIN_USAGE_SITES,
            EXPLAIN_USAGE_CHARS,
        );
        let verified_callers: Vec<String> = sites
            .into_iter()
            .filter(|site| !site.text.trim().is_empty())
            .map(|site| site.symbol)
            .collect();
        if verified_callers.is_empty() {
            continue;
        }
        let covers = |term: &str, candidate: &str| -> bool {
            let candidate_forms: std::collections::HashSet<String> =
                crate::query::tokens_with_camel_subtokens(candidate)
                    .into_iter()
                    .collect();
            crate::query::vocabulary::term_grounded_in_forms(term, &candidate_forms)
        };
        let covered = terms.iter().all(|term| {
            covers(term, &name) || verified_callers.iter().any(|caller| covers(term, caller))
        });
        if covered {
            qualified.push(id);
        }
    }
    debug_emit(
        config.recall.debug_flow,
        "evidence.caller_probe",
        &query,
        &[
            ("qualified", qualified.len().to_string()),
            (
                "ids",
                qualified
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            ),
        ],
    );
    if qualified.len() == 1 {
        qualified.first().copied()
    } else {
        None
    }
}

pub fn supplement_names(
    facade: &IndexFacade,
    config: &Settings,
    query: &str,
    extra: &[String],
    seen: &mut std::collections::HashSet<u32>,
    excerpt_cap: usize,
    rows: &mut Vec<(EvidenceItem, Citation)>,
) -> Vec<u32> {
    supplement_names_with_cap(
        facade,
        config,
        query,
        extra,
        seen,
        excerpt_cap,
        rows,
        EXPLAIN_NAME_ROWS,
    )
}

/// Name supplement under an explicit row cap (the default reproduces the
/// historical constant exactly).
#[allow(clippy::too_many_arguments)]
pub fn supplement_names_with_cap(
    facade: &IndexFacade,
    config: &Settings,
    query: &str,
    extra: &[String],
    seen: &mut std::collections::HashSet<u32>,
    excerpt_cap: usize,
    rows: &mut Vec<(EvidenceItem, Citation)>,
    max_rows: usize,
) -> Vec<u32> {
    // The question's own atoms first, then the grounded follow-up terms.
    // Each group keeps its own budget, so an interpreted term can never
    // crowd a question term out of the probe.
    // Query text is used as-is; no preamble focus transform.
    let mut query_terms: Vec<String> = Vec::new();
    for term in significant_terms(query) {
        if term.len() >= 2 && !query_terms.contains(&term) {
            query_terms.push(term);
        }
    }
    query_terms.truncate(EXPLAIN_NAME_TERMS);
    let mut extra_terms: Vec<String> = Vec::new();
    for term in extra {
        if term.len() >= 2 && !query_terms.contains(term) && !extra_terms.contains(term) {
            extra_terms.push(term.clone());
        }
    }
    extra_terms.truncate(EXPLAIN_NAME_TERMS);
    if query_terms.is_empty() && extra_terms.is_empty() {
        return Vec::new();
    }
    // Each term is satisfied by itself or by a stem of itself, so
    // "reranking" reaches `rerank`. Variants never add coverage: one term
    // still counts once.
    let variants_of = |terms: &[String]| -> Vec<Vec<String>> {
        terms
            .iter()
            .map(|term| crate::query::term_forms(term))
            .collect()
    };
    let whole_token = config.recall.name_supplement_whole_token;
    let query_variants = variants_of(&query_terms);
    let extra_variants = variants_of(&extra_terms);
    let matched_in = |terms: &[String], variants: &[Vec<String>], name: &str| -> usize {
        if whole_token {
            covered_term_count(terms, name, true)
        } else {
            let lower = name.to_lowercase();
            variants
                .iter()
                .filter(|forms| forms.iter().any(|form| lower.contains(form.as_str())))
                .count()
        }
    };
    let query_cov = |name: &str| matched_in(&query_terms, &query_variants, name);
    let extra_cov = |name: &str| matched_in(&extra_terms, &extra_variants, name);
    // Original-case tokens earn the case-sensitive preference below.
    let cased = case_tokens(query);
    // Deep probe: component matches sink hundreds deep under dilution,
    // so the pool needs the full matching set, not the serving top-N.
    // Reads are indexed and local; only four rows ever serve. A stem
    // probe follows when any term has one: BM25 matches words, not roots.
    let mut hits = Vec::new();
    for (terms, variants) in [
        (&query_terms, &query_variants),
        (&extra_terms, &extra_variants),
    ] {
        if terms.is_empty() {
            continue;
        }
        hits.extend(
            facade
                .search(&terms.join(" "), 1000, None, None, None)
                .unwrap_or_default(),
        );
        let stems: Vec<&String> = variants
            .iter()
            .filter_map(|forms| forms.get(1))
            .filter(|stem| !terms.contains(stem))
            .collect();
        if !stems.is_empty() {
            let probe: Vec<&str> = stems.iter().map(|stem| stem.as_str()).collect();
            hits.extend(
                facade
                    .search(&probe.join(" "), 1000, None, None, None)
                    .unwrap_or_default(),
            );
        }
    }
    // Merge BM25 candidates with a deterministic name scan. BM25 buries
    // component matches (RustParser beyond top 383 for "rust parser
    // work"); the scan guarantees coverage-2+ rows. Merged, ranked,
    // capped — strictly additive, keep-all.
    #[derive(Clone)]
    struct Candidate {
        id: u32,
        name: String,
        file: String,
        is_test: Option<bool>,
        query_cov: usize,
        cov: usize,
        case_hit: bool,
        kind: String,
        identity: RowIdentity,
    }
    let mut pool: Vec<Candidate> = Vec::new();
    for hit in hits.iter() {
        let cov = query_cov(&hit.name) + extra_cov(&hit.name);
        if cov == 0 {
            continue;
        }
        if seen.contains(&hit.symbol_id.value()) {
            continue;
        }
        let case_hit = cased.iter().any(|term| hit.name.contains(term.as_str()));
        let kind = format!("{:?}", hit.kind);
        let identity = RowIdentity {
            file: hit.file_path.clone(),
            symbol: hit.name.clone(),
            kind: kind.clone(),
            start_line: hit.line.saturating_sub(1),
            signature: truncate_excerpt(
                hit.signature.as_deref().unwrap_or("").trim(),
                EXPLAIN_ITEM_CHARS,
            ),
            doc: truncate_excerpt(
                hit.doc_comment.as_deref().unwrap_or("").trim(),
                EXPLAIN_ITEM_CHARS,
            ),
        };
        pool.push(Candidate {
            id: hit.symbol_id.value(),
            name: hit.name.clone(),
            file: hit.file_path.clone(),
            is_test: hit.is_test,
            query_cov: query_cov(&hit.name),
            cov,
            case_hit,
            kind,
            identity,
        });
    }
    let mut consider = |id: u32,
                        name: String,
                        file: String,
                        is_test: Option<bool>,
                        kind: String,
                        start_line: u32,
                        signature: Option<&str>,
                        doc: Option<&str>| {
        if seen.contains(&id) || pool.iter().any(|c| c.id == id) {
            return;
        }
        let cov = query_cov(&name) + extra_cov(&name);
        if cov < 2 {
            return;
        }
        let case_hit = cased.iter().any(|term| name.contains(term.as_str()));
        let identity = RowIdentity {
            file: file.clone(),
            symbol: name.clone(),
            kind: kind.clone(),
            start_line,
            signature: truncate_excerpt(signature.unwrap_or("").trim(), EXPLAIN_ITEM_CHARS),
            doc: truncate_excerpt(doc.unwrap_or("").trim(), EXPLAIN_ITEM_CHARS),
        };
        pool.push(Candidate {
            id,
            name,
            file,
            is_test,
            query_cov: query_cov(&identity.symbol),
            cov,
            case_hit,
            kind,
            identity,
        });
    };
    if config.recall.hybrid_search {
        let all_terms: Vec<String> = query_terms
            .iter()
            .chain(extra_terms.iter())
            .cloned()
            .collect();
        if let Ok(hits) = facade.search_name_segments(&all_terms, 1000) {
            for hit in hits {
                consider(
                    hit.symbol_id.value(),
                    hit.name.clone(),
                    hit.file_path.clone(),
                    hit.is_test,
                    format!("{:?}", hit.kind),
                    hit.line.saturating_sub(1),
                    hit.signature.as_deref(),
                    hit.doc_comment.as_deref(),
                );
            }
        }
    } else if config.recall.name_segment_lookup
        && facade.supports_name_supplement()
        && let Ok(hits) = facade.search_name_supplement(
            &query_terms
                .iter()
                .chain(extra_terms.iter())
                .cloned()
                .collect::<Vec<_>>(),
            1000,
        )
    {
        for hit in hits {
            consider(
                hit.symbol_id.value(),
                hit.name.clone(),
                hit.file_path.clone(),
                hit.is_test,
                format!("{:?}", hit.kind),
                hit.line.saturating_sub(1),
                hit.signature.as_deref(),
                hit.doc_comment.as_deref(),
            );
        }
    } else {
        let _ = facade.for_each_symbol(
            |symbol: crate::Symbol| -> Result<(), crate::storage::StorageError> {
                consider(
                    symbol.id.value(),
                    symbol.name.to_string(),
                    symbol.file_path.to_string(),
                    symbol.is_test,
                    format!("{:?}", symbol.kind),
                    symbol.range.start_line,
                    symbol.signature.as_deref(),
                    symbol.doc_comment.as_deref(),
                );
                Ok(())
            },
        );
    }
    pool.sort_by(|a, b| {
        b.query_cov
            .cmp(&a.query_cov)
            .then_with(|| b.cov.cmp(&a.cov))
            .then_with(|| {
                path_penalty_with_attribution(
                    &a.file,
                    &a.name,
                    a.is_test,
                    config.recall.is_test_attribution,
                )
                .cmp(&path_penalty_with_attribution(
                    &b.file,
                    &b.name,
                    b.is_test,
                    config.recall.is_test_attribution,
                ))
            })
            .then_with(|| (b.case_hit as u8).cmp(&(a.case_hit as u8)))
            .then_with(|| supplement_kind_rank(&a.kind).cmp(&supplement_kind_rank(&b.kind)))
            .then_with(|| a.name.len().cmp(&b.name.len()))
            .then_with(|| a.identity.cmp(&b.identity))
            .then_with(|| a.id.cmp(&b.id))
    });
    let mut added = Vec::new();
    for cand in pool.into_iter().take(max_rows) {
        if !seen.insert(cand.id) {
            continue;
        }
        let Some(sym_id) = crate::SymbolId::new(cand.id) else {
            continue;
        };
        let Some(symbol) = facade.get_symbol(sym_id) else {
            continue;
        };
        let (item, citation) =
            item_from_symbol(config, &symbol, Vec::new(), Vec::new(), excerpt_cap);
        rows.push((item, citation));
        added.push(cand.id);
    }
    added
}
pub(crate) fn collect_resolved(
    facade: &IndexFacade,
    config: &Settings,
    query: &str,
    intent: Intent,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
    omitted: &mut Vec<crate::Symbol>,
) {
    use crate::query::resolve::{SymbolResolution, resolve_symbol_or_id};
    let trimmed = query.trim();
    if let Some(rest) = trimmed.strip_prefix("symbol_id:") {
        match rest.trim().parse::<u32>() {
            Ok(id) => {
                match resolve_symbol_or_id(
                    facade,
                    &crate::query::resolve::SymbolTarget {
                        name: None,
                        symbol_id: Some(crate::query::resolve::LenientId(id)),
                    },
                    None,
                ) {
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
    // Proved location route: a Locate operation with a descriptive subject
    // resolves the whole subject or it does not steer at all. The legacy
    // first-token steer (`file` for `file watcher`) plus one-of-two subject
    // check misroutes to an ambiguity list of the wrong noun; this path
    // probes the full subject with exact identity and otherwise falls back
    // to recall with named doubt, never a convenient same-named target.
    {
        use crate::query::{Operation, Subject, interpret_structure};
        let structured = interpret_structure(query);
        if structured.operation == Operation::Locate {
            if let Subject::Descriptive(terms) = structured.subject {
                if let Some(id) = probe_subject_target_with_gate(
                    facade,
                    &terms,
                    limit,
                    config.recall.name_supplement_whole_token,
                ) {
                    if let Some(symbol) = facade.get_symbol(crate::SymbolId(id)) {
                        // Exact identity only: the probed id must still resolve.
                        collect_single(
                            facade,
                            config,
                            intent,
                            limit,
                            excerpt_cap,
                            evidence,
                            &symbol,
                        );
                        for item in evidence.items.iter_mut() {
                            item.fused_standing = u16::MAX;
                        }
                        return;
                    }
                }
                // No convenient first-token target: record the miss and run
                // recall below instead of an ambiguity list for one noun.
                evidence.gaps.push(Gap {
                    kind: "descriptive-subject-unresolved".to_string(),
                    detail: format!(
                        "locate subject '{}' has no single exact target; serving recall instead of first-token steer",
                        terms.join(" ")
                    ),
                });
                collect_recall(facade, query, limit, excerpt_cap, config, evidence);
                return;
            }
        }
        // Descriptive caller route: `which call sites use the output budget
        // helper?` names a target by behaviour, not by one token. Resolve
        // the whole subject to one callee and prove an incoming Calls edge
        // with a live call site before expanding; ambiguity or a miss serves
        // bounded recall with named doubt, never a same-named pick.
        if structured.operation == Operation::ListCallers {
            if let Subject::Descriptive(terms) = structured.subject {
                if let Some(id) = probe_caller_target(facade, config, &terms, limit) {
                    if let Some(symbol) = facade.get_symbol(crate::SymbolId(id)) {
                        collect_single(
                            facade,
                            config,
                            intent,
                            limit,
                            excerpt_cap,
                            evidence,
                            &symbol,
                        );
                        for item in evidence.items.iter_mut() {
                            item.fused_standing = u16::MAX;
                        }
                        return;
                    }
                }
                evidence.gaps.push(Gap {
                    kind: "descriptive-caller-unresolved".to_string(),
                    detail: format!(
                        "caller subject '{}' has no single source-verified callee; serving recall instead of a same-named pick",
                        terms.join(" ")
                    ),
                });
                // Recall over the stripped subject, not the full ask:
                // the frame verb (`uses`/`calls`) is symbol-shaped and
                // would flood the lexical pool with same-named utilities.
                collect_recall(
                    facade,
                    &terms.join(" "),
                    limit,
                    excerpt_cap,
                    config,
                    evidence,
                );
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
    // A steered token that merely mentions an ambiguous name is not the
    // question's subject: the candidate list would answer a question nobody
    // asked, so note the ambiguity and keep trying exactly as a miss does.
    let subject = steer_is_subject(query);
    for name in attempts {
        match resolve_symbol_or_id(
            facade,
            &crate::query::resolve::SymbolTarget {
                name: Some(name.clone()),
                symbol_id: None,
            },
            None,
        ) {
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
            SymbolResolution::Ambiguous {
                name: ambiguous_name,
                candidates,
            } => {
                if subject {
                    collect_ambiguous(
                        facade,
                        limit,
                        excerpt_cap,
                        config,
                        evidence,
                        candidates,
                        omitted,
                        intent == Intent::Definition,
                    );
                    return;
                }
                evidence
                    .gaps
                    .push(ambiguity_gap(&ambiguous_name, &candidates));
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
pub(crate) fn collect_single(
    facade: &IndexFacade,
    config: &Settings,
    intent: Intent,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
    symbol: &crate::Symbol,
) {
    let id = symbol.id;
    let mut indexed_callers = facade.get_calling_functions(id);
    let callers = edge_names(&indexed_callers);
    let callees = edge_names(&facade.get_called_functions(id));
    let (item, citation) = item_from_symbol(config, symbol, callers, callees, excerpt_cap);
    evidence.citations.push(citation);
    evidence.items.push(item);
    evidence.scope = "single-symbol".to_string();
    if intent == Intent::CallerSeeking {
        // Callers are the answer; the target rides first for context.
        if indexed_callers.is_empty() {
            evidence.gaps.push(Gap {
                kind: "no-indexed-callers".into(),
                detail: format!(
                    "No indexed callers of '{}'; calls outside the indexed graph were not assessed",
                    symbol.name
                ),
            });
        }
        indexed_callers.retain(|caller| caller.id != id);
        indexed_callers.sort_by_key(|caller| {
            (
                caller.is_test == Some(true),
                path_penalty_with_attribution(
                    &caller.file_path,
                    &caller.name,
                    caller.is_test,
                    config.recall.is_test_attribution,
                ),
                caller.id.value(),
            )
        });
        let available = limit.saturating_sub(evidence.items.len());
        if indexed_callers.len() > available {
            evidence.gaps.push(Gap {
                kind: "callers-capped".into(),
                detail: format!(
                    "collecting {available} of {} indexed callers",
                    indexed_callers.len()
                ),
            });
        }
        for caller in indexed_callers.into_iter().take(available) {
            let (item, citation) =
                item_from_symbol(config, &caller, Vec::new(), Vec::new(), excerpt_cap);
            evidence.citations.push(citation);
            evidence.items.push(item);
        }
    }
    evidence.answer_keys = vec![symbol.name.to_string()];
}

/// Ambiguity lists instead of guessing; prose would pick a winner.
/// Caller-seeking ambiguity carries each candidate's callers: the
/// question was "who calls", so every candidate answers it for itself.
/// Candidates that are the same code under two index ids collapse first:
/// a stale index makes one definition look like two, and a fake ambiguity
/// would cost the answer its prose and its snippet.
pub(crate) fn collect_ambiguous(
    facade: &IndexFacade,
    limit: usize,
    excerpt_cap: usize,
    config: &Settings,
    evidence: &mut Evidence,
    ambiguous: Vec<crate::Symbol>,
    omitted: &mut Vec<crate::Symbol>,
    definition_shaped: bool,
) {
    let mut candidates = ambiguous;
    candidates.sort_by_key(|s| {
        (
            s.is_test == Some(true),
            path_penalty_with_attribution(
                &s.file_path,
                &s.name,
                s.is_test,
                config.recall.is_test_attribution,
            ),
            s.id.value(),
        )
    });
    if config.recall.ambiguity_steering {
        let facts = crate::explain::policy::AmbiguityFacts {
            definition_shaped,
            candidate_kinds: candidates
                .iter()
                .map(|candidate| format!("{:?}", candidate.kind))
                .collect(),
        };
        let kind_steer = crate::explain::policy::gated_ambiguity_steer_index(true, &facts);
        if let Some(index) = kind_steer
            && let Some(chosen) = candidates.get(index)
        {
            let chosen = chosen.clone();
            let total = candidates.len();
            evidence.gaps.push(Gap {
                kind: "ambiguity-steered".to_string(),
                detail: format!(
                    "definition-shaped question steered to {} ({}); serving 1 of {total} same-named candidates",
                    chosen.name, chosen.id.value()
                ),
            });
            collect_single(
                facade,
                config,
                Intent::Definition,
                limit,
                excerpt_cap,
                evidence,
                &chosen,
            );
            return;
        }
    }
    let total = candidates.len();
    // Keep the complete resolved identity set for the ambiguity gap. The
    // serving cap applies to live-source inspection and rendered rows, not
    // to the fact that resolution found more definitions.
    let all_candidates = candidates.clone();
    candidates.truncate(limit.max(1));
    omitted.extend(all_candidates.iter().skip(candidates.len()).cloned());
    if total > candidates.len() {
        evidence.gaps.push(Gap {
            kind: "target-cap".into(),
            detail: format!("{} of {total} candidate definitions inspected; refine with a symbol_id or qualified name", candidates.len()),
        });
    }
    let mut rows = Vec::with_capacity(candidates.len());
    for candidate in &candidates {
        let callers = edge_names(&facade.get_calling_functions(candidate.id));
        let callees = edge_names(&facade.get_called_functions(candidate.id));
        rows.push(item_from_symbol(
            config,
            candidate,
            callers,
            callees,
            excerpt_cap,
        ));
    }
    let (rows, merged) = collapse_rows(rows);
    if merged > 0 {
        evidence.gaps.push(Gap {
            kind: "duplicate-rows".to_string(),
            detail: format!(
                "{merged} candidate(s) were the same definition under a second index id"
            ),
        });
    }
    for (item, citation) in rows {
        evidence.citations.push(citation);
        evidence.items.push(item);
    }
    let names: Vec<String> = evidence
        .items
        .iter()
        .map(|item| item.symbol.clone())
        .collect();
    if evidence.items.len() == 1 && total <= limit.max(1) {
        // One definition after folding: this is a resolution, not a list.
        evidence.answer_keys = names;
        evidence.scope = "single-symbol".to_string();
        return;
    }
    if let Some(first) = all_candidates.first().map(|symbol| symbol.name.to_string())
        && all_candidates
            .iter()
            .all(|symbol| symbol.name.as_ref() == first.as_str())
    {
        evidence.gaps.push(ambiguity_gap(&first, &all_candidates));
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
        && q.chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == ':' || c == '.')
        && q.chars().any(|c| c.is_alphanumeric())
    {
        return Some(q.to_string());
    }
    None
}

/// Phase label for candidates withheld by the bounded acquisition probe.
const TARGETED_ACQUISITION_PHASE: &str = "targeted-acquisition";

/// True when the bounded capability/domain-filtered acquisition probe may
/// inspect an unresolved or conceptual pool. Exact, definition, caller,
/// file, card, ambiguity, document-path/document-lead routes and pools with
/// an already healthy code answer are excluded.
#[must_use]
pub fn targeted_acquisition_eligible(
    intent: Intent,
    query: &str,
    evidence: &Evidence,
    investigation: &crate::explain::investigation::Investigation,
) -> bool {
    if !matches!(intent, Intent::Conceptual | Intent::Unknown) {
        return false;
    }
    let content = crate::query::query_content(query);
    if content.content_terms.is_empty() {
        return false;
    }
    if crate::query::is_path_query(query)
        || crate::query::is_exact_id_query(query)
        || crate::explain::docs::document_path(query).is_some()
    {
        return false;
    }
    if matches!(
        content.operation,
        crate::query::Operation::Lookup
            | crate::query::Operation::Define
            | crate::query::Operation::ListCallers
            | crate::query::Operation::Tour
    ) {
        return false;
    }
    if evidence.list_only
        || evidence.card_text.is_some()
        || !evidence.card_files.is_empty()
        || evidence.scope != "none"
        || !evidence.docs.is_empty()
        || !investigation.document_candidates.is_empty()
        || !investigation.document_links.is_empty()
        || !investigation.targets.is_empty()
    {
        return false;
    }
    !has_healthy_code_answer(evidence, &content.content_terms)
}

fn omit_probe_hit(
    facade: &IndexFacade,
    symbol_id: u32,
    reason: &'static str,
    investigation: &mut crate::explain::investigation::Investigation,
    gaps: &mut Vec<Gap>,
) {
    let Some(symbol) = facade.get_symbol(crate::SymbolId(symbol_id)) else {
        gaps.push(Gap {
            kind: "targeted-acquisition-unbacked".to_string(),
            detail: format!(
                "targeted acquisition probe hit symbol {symbol_id} has no indexed symbol body"
            ),
        });
        return;
    };
    investigation
        .omitted_candidates
        .push(crate::explain::investigation::Candidate::from_symbol(
            &symbol,
            TARGETED_ACQUISITION_PHASE,
            reason,
        ));
}

/// One bounded capability/domain-filtered acquisition probe for eligible
/// unresolved or conceptual pools. Reuses `search_gated`, shared query
/// content terms, the capability table, live-verified row builders, and
/// identity collapse. Read-only: returns the number of rows appended to
/// `evidence`; every inspected hit that was not served is accounted through
/// `investigation.omitted_candidates` or an explicit gap.
pub fn probe_targeted_acquisition(
    facade: &IndexFacade,
    config: &Settings,
    intent: Intent,
    query: &str,
    limit: usize,
    excerpt_cap: usize,
    evidence: &mut Evidence,
    investigation: &mut crate::explain::investigation::Investigation,
) -> usize {
    if !targeted_acquisition_eligible(intent, query, evidence, investigation) {
        return 0;
    }
    let content = crate::query::query_content(query);
    let table = capability_table();
    let query_domains: Vec<String> = capability_of_query(table, &content.content_terms)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    if query_domains.is_empty() {
        return 0;
    }
    let search_text = content.content_terms.join(" ");
    let rows = match facade.search_gated(&search_text, EXPLAIN_RECALL_DEPTH, None, None, None) {
        Ok(rows) => rows,
        Err(detail) => {
            evidence.gaps.push(Gap {
                kind: "targeted-acquisition-degraded".to_string(),
                detail: format!("targeted acquisition probe unavailable: {detail}"),
            });
            return 0;
        }
    };
    investigation.rounds.push("targeted-acquisition");
    let query_domain_set: HashSet<&str> = query_domains.iter().map(String::as_str).collect();
    let served_ids: HashSet<u32> = evidence.items.iter().map(|item| item.symbol_id).collect();
    let served_identities: HashSet<RowIdentity> =
        evidence.items.iter().map(row_identity_key).collect();
    let mut seen_hits: HashSet<u32> = HashSet::new();
    let mut qualified: Vec<(EvidenceItem, Citation)> = Vec::new();
    for hit in rows
        .kept
        .into_iter()
        .chain(rows.demoted)
        .chain(rows.unjudged)
    {
        let id = hit.symbol_id.value();
        if !seen_hits.insert(id) {
            continue;
        }
        if served_ids.contains(&id) {
            continue;
        }
        let domains = crate::query::classify_symbol(
            table,
            &hit.name,
            &hit.module_path,
            hit.doc_comment.as_deref().unwrap_or(""),
        );
        let attached = domains
            .first()
            .is_some_and(|(domain, _)| query_domain_set.contains(domain.as_str()));
        if !attached {
            omit_probe_hit(
                facade,
                id,
                "outside-query-domain",
                investigation,
                &mut evidence.gaps,
            );
            continue;
        }
        let (item, citation) = item_from_search(config, &hit, excerpt_cap);
        if served_identities.contains(&row_identity_key(&item)) {
            omit_probe_hit(
                facade,
                id,
                "duplicate-existing-row",
                investigation,
                &mut evidence.gaps,
            );
            continue;
        }
        qualified.push((item, citation));
    }
    let qualified_ids: Vec<u32> = qualified.iter().map(|(item, _)| item.symbol_id).collect();
    let (collapsed, merged) = collapse_rows(qualified);
    let survivor_ids: HashSet<u32> = collapsed.iter().map(|(item, _)| item.symbol_id).collect();
    if merged > 0 {
        evidence.gaps.push(Gap {
            kind: "duplicate-rows".to_string(),
            detail: format!(
                "{merged} candidate(s) were the same definition under a second index id"
            ),
        });
        for id in qualified_ids {
            if !survivor_ids.contains(&id) {
                omit_probe_hit(
                    facade,
                    id,
                    "duplicate-identity",
                    investigation,
                    &mut evidence.gaps,
                );
            }
        }
    }
    let cap = EXPLAIN_NAME_ROWS.min(limit.max(1));
    let mut added = 0usize;
    for (index, (item, citation)) in collapsed.into_iter().enumerate() {
        if index < cap {
            evidence.items.push(item);
            evidence.citations.push(citation);
            added += 1;
        } else {
            let id = item.symbol_id;
            omit_probe_hit(facade, id, "probe-cap", investigation, &mut evidence.gaps);
        }
    }
    added
}

/// Relation families the operation collector may request. Configuration and
/// documentation relations have no existing safe graph API and are not
/// registered; those requests never fan out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FanoutRelation {
    /// Symbols that call the seed.
    Callers,
    /// Symbols called by the seed.
    Callees,
    /// Implementers of a trait/interface seed.
    Implementations,
    /// Symbols using the seed.
    Usages,
    /// Test-attributed callers of the seed.
    Tests,
}

impl FanoutRelation {
    /// Stable label for audits and omissions.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Callers => "callers",
            Self::Callees => "callees",
            Self::Implementations => "implementations",
            Self::Usages => "usages",
            Self::Tests => "tests",
        }
    }
}

/// Per-relation cap for operation fan-out rows.
pub const EXPLAIN_FANOUT_PER_RELATION: usize = 2;
/// Total cap across all requested relations for one fan-out pass.
pub const EXPLAIN_FANOUT_TOTAL: usize = 3;

/// Explicit operation/relation request table. Only conceptual mechanism and
/// caller-seeking questions on recall routes fan out; exact/definition/
/// orientation/unknown intents, file/document paths, and unrelated operations
/// never request a relation. Explicit relation words add their matching
/// relation; otherwise the operation's default relation is used.
#[must_use]
pub fn fanout_relations(
    operation: crate::query::Operation,
    intent: Intent,
    query: &str,
) -> Vec<FanoutRelation> {
    if !matches!(intent, Intent::Conceptual | Intent::CallerSeeking) {
        return Vec::new();
    }
    if crate::query::is_path_query(query)
        || crate::query::is_exact_id_query(query)
        || crate::explain::docs::document_path(query).is_some()
    {
        return Vec::new();
    }
    let terms = crate::query::significant_terms(query);
    let mut relations = Vec::new();
    if operation == crate::query::Operation::Explain && intent == Intent::Conceptual {
        relations.push(FanoutRelation::Callees);
    }
    if operation == crate::query::Operation::ListCallers && intent == Intent::CallerSeeking {
        relations.push(FanoutRelation::Callers);
    }
    if terms
        .iter()
        .any(|term| crate::query::term_matches_token("implement", term))
    {
        relations.push(FanoutRelation::Implementations);
    }
    if terms
        .iter()
        .any(|term| crate::query::term_matches_token("usage", term))
    {
        relations.push(FanoutRelation::Usages);
    }
    if terms
        .iter()
        .any(|term| crate::query::term_matches_token("test", term))
    {
        relations.push(FanoutRelation::Tests);
    }
    relations.sort();
    relations.dedup();
    relations
}

/// True when the operation fan-out collector may inspect a route. Recall
/// routes only; exact/definition/caller-resolved/file/ambiguity/card/document
/// link paths and unrelated operations are excluded before any graph read.
#[must_use]
pub fn fanout_eligible(
    intent: Intent,
    operation: crate::query::Operation,
    query: &str,
    evidence: &Evidence,
    investigation: &crate::explain::investigation::Investigation,
) -> bool {
    if !matches!(intent, Intent::Conceptual | Intent::CallerSeeking) {
        return false;
    }
    if !matches!(
        operation,
        crate::query::Operation::Explain | crate::query::Operation::ListCallers
    ) {
        return false;
    }
    if crate::query::is_path_query(query)
        || crate::query::is_exact_id_query(query)
        || crate::explain::docs::document_path(query).is_some()
    {
        return false;
    }
    if evidence.scope != "none"
        || evidence.list_only
        || evidence.card_text.is_some()
        || !evidence.card_files.is_empty()
        || !investigation.targets.is_empty()
        || !investigation.document_links.is_empty()
    {
        return false;
    }
    !fanout_relations(operation, intent, query).is_empty()
}

fn omit_fanout_symbol(
    symbol: &crate::Symbol,
    reason: &'static str,
    investigation: &mut crate::explain::investigation::Investigation,
) {
    investigation
        .omitted_candidates
        .push(crate::explain::investigation::Candidate::from_symbol(
            symbol,
            "operation-fanout",
            reason,
        ));
}

fn fanout_relation_symbols(
    facade: &IndexFacade,
    relation: FanoutRelation,
    seed_id: crate::SymbolId,
) -> Vec<crate::Symbol> {
    match relation {
        FanoutRelation::Callers => facade.get_calling_functions(seed_id),
        FanoutRelation::Callees => facade.get_called_functions(seed_id),
        FanoutRelation::Implementations => facade.get_implementations(seed_id),
        FanoutRelation::Usages => facade.get_used_by(seed_id),
        FanoutRelation::Tests => facade
            .get_calling_functions(seed_id)
            .into_iter()
            .filter(|symbol| {
                test_attribution(&symbol.file_path, &symbol.name, symbol.is_test)
                    .is_test_or_fixture()
            })
            .collect(),
    }
}

/// One bounded operation-specific relation collector. Reuses existing facade
/// graph reads and `item_from_symbol` live verification; appends only new
/// rows and citations in lockstep, never reorders existing evidence or
/// anchors, and accounts every considered row through
/// `Investigation.omitted_candidates` with phase/reason/freshness. Not called
/// from retrieval until calibrated.
pub fn collect_operation_fanout(
    facade: &IndexFacade,
    config: &Settings,
    operation: crate::query::Operation,
    intent: Intent,
    query: &str,
    excerpt_cap: usize,
    seeds: &[EvidenceItem],
    evidence: &mut Evidence,
    investigation: &mut crate::explain::investigation::Investigation,
) -> usize {
    if seeds.is_empty() || !fanout_eligible(intent, operation, query, evidence, investigation) {
        return 0;
    }
    let relations = fanout_relations(operation, intent, query);
    if relations.is_empty() {
        return 0;
    }
    investigation.rounds.push("operation-fanout");
    let seed_ids: HashSet<u32> = seeds.iter().map(|seed| seed.symbol_id).collect();
    let served_ids: HashSet<u32> = evidence.items.iter().map(|item| item.symbol_id).collect();
    let served_identities: HashSet<RowIdentity> =
        evidence.items.iter().map(row_identity_key).collect();
    let mut considered_ids: HashSet<u32> = HashSet::new();
    let mut accepted: Vec<(EvidenceItem, Citation, crate::Symbol)> = Vec::new();
    for relation in relations {
        let mut symbols: Vec<crate::Symbol> = Vec::new();
        for seed in seeds.iter().take(EXPLAIN_GRAPH_SEEDS) {
            let Some(seed_id) = crate::SymbolId::new(seed.symbol_id) else {
                continue;
            };
            symbols.extend(fanout_relation_symbols(facade, relation, seed_id));
        }
        symbols.sort_by(|left, right| {
            (
                path_penalty_with_attribution(
                    &left.file_path,
                    &left.name,
                    left.is_test,
                    config.recall.is_test_attribution,
                ),
                left.id.value(),
            )
                .cmp(&(
                    path_penalty_with_attribution(
                        &right.file_path,
                        &right.name,
                        right.is_test,
                        config.recall.is_test_attribution,
                    ),
                    right.id.value(),
                ))
        });
        symbols.dedup_by_key(|symbol| symbol.id.value());
        let mut per_relation = 0usize;
        for symbol in symbols {
            let id = symbol.id.value();
            if seed_ids.contains(&id) || !considered_ids.insert(id) {
                continue;
            }
            if per_relation >= EXPLAIN_FANOUT_PER_RELATION {
                omit_fanout_symbol(&symbol, "relation-cap", investigation);
                continue;
            }
            per_relation += 1;
            if served_ids.contains(&id) {
                continue;
            }
            let (item, citation) =
                item_from_symbol(config, &symbol, Vec::new(), Vec::new(), excerpt_cap);
            if served_identities.contains(&row_identity_key(&item)) {
                omit_fanout_symbol(&symbol, "duplicate-existing-row", investigation);
                continue;
            }
            accepted.push((item, citation, symbol));
        }
    }
    let accepted_ids: Vec<u32> = accepted.iter().map(|(item, _, _)| item.symbol_id).collect();
    let collapsed = collapse_rows(
        accepted
            .iter()
            .map(|(item, citation, _)| (item.clone(), citation.clone()))
            .collect(),
    );
    let (collapsed, merged) = collapsed;
    if merged > 0 {
        evidence.gaps.push(Gap {
            kind: "duplicate-rows".to_string(),
            detail: format!(
                "{merged} candidate(s) were the same definition under a second index id"
            ),
        });
        let survivor_ids: HashSet<u32> = collapsed.iter().map(|(item, _)| item.symbol_id).collect();
        for (_, _, symbol) in &accepted {
            if accepted_ids.contains(&symbol.id.value())
                && !survivor_ids.contains(&symbol.id.value())
            {
                omit_fanout_symbol(symbol, "duplicate-identity", investigation);
            }
        }
    }
    let mut added = 0usize;
    for (item, citation) in collapsed {
        if added >= EXPLAIN_FANOUT_TOTAL {
            if let Some(symbol) = facade.get_symbol(crate::SymbolId(item.symbol_id)) {
                omit_fanout_symbol(&symbol, "total-cap", investigation);
            }
            continue;
        }
        evidence.items.push(item);
        evidence.citations.push(citation);
        added += 1;
    }
    added
}
