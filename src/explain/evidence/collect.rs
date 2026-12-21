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

/// Bounded descriptive-subject probe: one candidate lookup, exact identity.
/// Returns the symbol id when a single gated hit covers the descriptive
/// terms; ambiguous (two ids sharing a display name), missing, or unresolved
/// subjects return `None` with no graph walk. Existing caps only.
#[must_use]
pub fn probe_subject_target(facade: &IndexFacade, terms: &[String], depth: usize) -> Option<u32> {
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
        let lower = hit.name.to_lowercase();
        if terms
            .iter()
            .all(|term| lower.contains(&term.to_lowercase()))
        {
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
        if path_penalty(&file, &name) > 0 {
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
            use std::collections::HashSet;
            let mut query_forms: Vec<String> = vec![term.to_lowercase()];
            for stem in crate::query::stem_variants(term) {
                if stem.len() >= 3 && !query_forms.contains(&stem) {
                    query_forms.push(stem);
                }
            }
            let mut candidate_forms: HashSet<String> = HashSet::new();
            for token in crate::query::tokens_with_camel_subtokens(candidate) {
                candidate_forms.insert(token.clone());
                for stem in crate::query::stem_variants(&token) {
                    candidate_forms.insert(stem);
                }
            }
            query_forms
                .iter()
                .any(|form| candidate_forms.contains(form))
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
            .map(|term| {
                let mut all = vec![term.clone()];
                all.extend(
                    crate::query::stem_variants(term)
                        .into_iter()
                        .filter(|stem| stem.len() >= 3),
                );
                all
            })
            .collect()
    };
    let query_variants = variants_of(&query_terms);
    let extra_variants = variants_of(&extra_terms);
    let matched_in = |variants: &[Vec<String>], lower_name: &str| -> usize {
        variants
            .iter()
            .filter(|forms| forms.iter().any(|form| lower_name.contains(form.as_str())))
            .count()
    };
    let query_cov = |lower_name: &str| matched_in(&query_variants, lower_name);
    let extra_cov = |lower_name: &str| matched_in(&extra_variants, lower_name);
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
        query_cov: usize,
        cov: usize,
        case_hit: bool,
        kind: String,
        identity: RowIdentity,
    }
    let mut pool: Vec<Candidate> = Vec::new();
    for hit in hits.iter() {
        let lower = hit.name.to_lowercase();
        let cov = query_cov(&lower) + extra_cov(&lower);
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
            query_cov: query_cov(&lower),
            cov,
            case_hit,
            kind,
            identity,
        });
    }
    let _ = facade.for_each_symbol(
        |symbol: crate::Symbol| -> Result<(), crate::storage::StorageError> {
            let id = symbol.id.value();
            if seen.contains(&id) {
                return Ok(());
            }
            if pool.iter().any(|c| c.id == id) {
                return Ok(());
            }
            let name = symbol.name.to_string();
            let lower = name.to_lowercase();
            let cov = query_cov(&lower) + extra_cov(&lower);
            if cov >= 2 {
                let case_hit = cased.iter().any(|term| name.contains(term.as_str()));
                let kind = format!("{:?}", symbol.kind);
                let file = symbol.file_path.to_string();
                let identity = RowIdentity {
                    file: file.clone(),
                    symbol: name.clone(),
                    kind: kind.clone(),
                    start_line: symbol.range.start_line,
                    signature: truncate_excerpt(
                        symbol.signature.as_deref().unwrap_or("").trim(),
                        EXPLAIN_ITEM_CHARS,
                    ),
                    doc: truncate_excerpt(
                        symbol.doc_comment.as_deref().unwrap_or("").trim(),
                        EXPLAIN_ITEM_CHARS,
                    ),
                };
                pool.push(Candidate {
                    id,
                    name,
                    file,
                    query_cov: query_cov(&lower),
                    cov,
                    case_hit,
                    kind,
                    identity,
                });
            }
            Ok(())
        },
    );
    pool.sort_by(|a, b| {
        b.query_cov
            .cmp(&a.query_cov)
            .then_with(|| b.cov.cmp(&a.cov))
            .then_with(|| path_penalty(&a.file, &a.name).cmp(&path_penalty(&b.file, &b.name)))
            .then_with(|| (b.case_hit as u8).cmp(&(a.case_hit as u8)))
            .then_with(|| supplement_kind_rank(&a.kind).cmp(&supplement_kind_rank(&b.kind)))
            .then_with(|| a.name.len().cmp(&b.name.len()))
            .then_with(|| a.identity.cmp(&b.identity))
            .then_with(|| a.id.cmp(&b.id))
    });
    let mut added = Vec::new();
    for cand in pool.into_iter().take(EXPLAIN_NAME_ROWS) {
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
    use crate::mcp::service::{SymbolResolution, resolve_symbol_or_id};
    let trimmed = query.trim();
    if let Some(rest) = trimmed.strip_prefix("symbol_id:") {
        match rest.trim().parse::<u32>() {
            Ok(id) => {
                match resolve_symbol_or_id(
                    facade,
                    &crate::mcp::service::SymbolTarget {
                        name: None,
                        symbol_id: Some(crate::mcp::service::LenientId(id)),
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
                if let Some(id) = probe_subject_target(facade, &terms, limit) {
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
                collect_recall(facade, query, limit, excerpt_cap, config, evidence);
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
            &crate::mcp::service::SymbolTarget {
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
                path_penalty(&caller.file_path, &caller.name),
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
) {
    let mut candidates = ambiguous;
    candidates.sort_by_key(|s| {
        (
            s.is_test == Some(true),
            path_penalty(&s.file_path, &s.name),
            s.id.value(),
        )
    });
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
