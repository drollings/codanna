//! Recall pool fusion and recall collection.

use super::*;

/// Fuse lexical + semantic pools with the frozen kernel, deduped by
/// identity with per-row leg tags. Deep vector ids with lexical
/// backing leave via the existing rank floor; lone deep ids stay —
/// the floor removes redundancy, never coverage. No new constants,
/// no new config keys.
/// Make the fuse helper reachable from integration tests.
pub fn fuse_pools(
    lexical_pooled: Vec<(EvidenceItem, Citation)>,
    semantic_pooled: Vec<(EvidenceItem, Citation)>,
) -> Vec<(EvidenceItem, Citation)> {
    type Row = (EvidenceItem, Citation);
    let lexical_ids: Vec<SymbolId> = lexical_pooled
        .iter()
        .map(|(item, _)| SymbolId(item.symbol_id))
        .collect();
    let mut semantic_ids: Vec<SymbolId> = semantic_pooled
        .iter()
        .map(|(item, _)| SymbolId(item.symbol_id))
        .collect();
    let lexical_set: HashSet<_> = lexical_ids.iter().copied().collect();
    // The floor uses the original vector positions. Fusion ranks only surviving votes.
    let dropped: HashSet<_> =
        rank_floor_ids(&semantic_ids, &lexical_set, DEFAULT_VECTOR_RANK_FLOOR)
            .copied()
            .collect();
    semantic_ids.retain(|id| !dropped.contains(id));
    let semantic_set: HashSet<_> = semantic_ids.iter().copied().collect();
    let mut by_id: HashMap<SymbolId, Row> = HashMap::new();
    for (item, citation) in lexical_pooled {
        by_id.insert(SymbolId(item.symbol_id), (item, citation));
    }
    for (item, citation) in semantic_pooled {
        by_id
            .entry(SymbolId(item.symbol_id))
            .or_insert((item, citation));
    }
    let identities: HashMap<_, _> = by_id
        .iter()
        .map(|(id, (item, _))| (*id, row_identity_key(item)))
        .collect();
    let fused = rrf_fuse_by(&[lexical_ids, semantic_ids], |a, b| {
        identities[a]
            .cmp(&identities[b])
            // Identical content retains the historical decimal-text tie order.
            .then_with(|| a.0.to_string().cmp(&b.0.to_string()))
    });
    let mut fused_rows = Vec::with_capacity(fused.len());
    // Every payload has at least one vote: only vector votes with lexical backing can drop.
    for (id, _) in fused {
        let (mut item, citation) = by_id.remove(&id).expect("fused id has a payload");
        let mut voted = Vec::new();
        if lexical_set.contains(&id) {
            voted.push(Rung::Precise);
        }
        if semantic_set.contains(&id) {
            voted.push(Rung::Vector);
        }
        item.recall_rungs = voted;
        fused_rows.push((item, citation));
    }
    // Preserve fused retrieval standing for the downstream deterministic ranker.
    for (position, (item, _)) in fused_rows.iter_mut().enumerate() {
        item.fused_standing = u16::MAX - (position.min(u16::MAX as usize) as u16);
    }
    fused_rows
}

/// Merge one recall leg's doctrine verdict into an accumulated verdict:
/// abstention is OR, reasons accumulate in first-seen order without
/// duplicates. The one doctrine-merge owner for every recall-leg join.
#[must_use]
pub fn merge_leg_doctrine(
    abstained: bool,
    reasons: &[String],
    next_abstained: bool,
    next_reasons: &[String],
) -> (bool, Vec<String>) {
    let mut merged = reasons.to_vec();
    for reason in next_reasons {
        if !merged.contains(reason) {
            merged.push(reason.clone());
        }
    }
    (abstained || next_abstained, merged)
}

pub(crate) fn collect_recall(
    facade: &IndexFacade,
    query: &str,
    limit: usize,
    excerpt_cap: usize,
    config: &Settings,
    evidence: &mut Evidence,
) {
    collect_recall_with_depth(
        facade,
        query,
        limit,
        excerpt_cap,
        config,
        evidence,
        EXPLAIN_RECALL_DEPTH,
    );
}

/// Requested per-probe recall depth: the legacy expression
/// (`max_candidates` decoupled only by the serving limit). The former
/// probe-depth gate was retired after its calibration bracket
/// regressed (4 fixes / 15 regressions); the parameter is retained
/// for call-site compatibility and ignored.
#[must_use]
pub fn explain_recall_requested_depth(
    max_candidates: usize,
    limit: usize,
    _explain_probe_depth: bool,
) -> usize {
    max_candidates.max(limit).max(1)
}

/// Depth-aware recall collection; the default depth cap reproduces the
/// historical `collect_recall` behavior exactly.
#[allow(clippy::too_many_arguments)]
pub fn collect_recall_with_depth(
    facade: &IndexFacade,
    query: &str,
    limit: usize,
    excerpt_cap: usize,
    config: &Settings,
    evidence: &mut Evidence,
    depth_cap: usize,
) {
    let retrieval = query;
    if retrieval != query {
        debug_emit(
            config.recall.debug_flow,
            "query.focus",
            query,
            &[
                ("focused", retrieval.to_string()),
                ("original_chars", query.chars().count().to_string()),
                ("focused_chars", retrieval.chars().count().to_string()),
            ],
        );
    }
    let requested_depth = explain_recall_requested_depth(
        config.recall.max_candidates,
        limit,
        config.recall.explain_probe_depth,
    );
    let depth = requested_depth.min(depth_cap.max(1));
    if depth < requested_depth {
        evidence.gaps.push(Gap {
            kind: "recall-depth-cap".into(),
            detail: format!("explain capped the requested recall depth of {requested_depth} at {depth} per probe"),
        });
    }
    // Rows pool at depth; the shared order-and-trim in `collect` aligns
    // citations and cuts to the serving limit after advisory ordering.
    type Row = (EvidenceItem, Citation);
    let mut serve = |rows: Vec<Row>, rung: &str| {
        evidence.recall_rung = Some(rung.to_string());
        evidence.answer_keys = rows.iter().map(|(item, _)| item.symbol.clone()).collect();
        for (item, citation) in rows {
            evidence.items.push(item);
            evidence.citations.push(citation);
        }
    };
    let lexical = || {
        let lexical_start = std::time::Instant::now();
        let mut lexical_pooled: Vec<Row> = Vec::new();
        let mut lexical_doctrine: Option<(bool, Vec<String>)> = None;
        let mut lexical_err: Option<String> = None;
        match facade.search_gated(retrieval, depth, None, None, None) {
            Ok(rows) => {
                lexical_doctrine = Some((rows.doctrine_abstained, rows.doctrine_reasons.clone()));
                let mut seen = std::collections::HashSet::new();
                for hit in rows
                    .kept
                    .into_iter()
                    .chain(rows.demoted)
                    .chain(rows.unjudged)
                {
                    if !seen.insert(hit.symbol_id.value()) {
                        continue;
                    }
                    lexical_pooled.push(item_from_search(config, &hit, excerpt_cap));
                }
            }
            Err(detail) => lexical_err = Some(detail.to_string()),
        }
        // Root probe: the question's inflected words ("reranking") never match
        // the roots code is named in ("rerank"), so the lexical leg misses the
        // very row the question is about. A second gated search over the stems
        // joins the same lexical pool, ranked behind the literal hits. One
        // extra indexed read, no new rung, no new kernel.
        let stems: Vec<String> = significant_terms(retrieval)
            .iter()
            .flat_map(|term| crate::query::stem_variants(term))
            .filter(|stem| stem.len() >= 4)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        if config.recall.ladder && !stems.is_empty() {
            let mut seen: std::collections::HashSet<u32> = lexical_pooled
                .iter()
                .map(|(item, _)| item.symbol_id)
                .collect();
            if let Ok(rows) = facade.search_gated(&stems.join(" "), depth, None, None, None) {
                for hit in rows
                    .kept
                    .into_iter()
                    .chain(rows.demoted)
                    .chain(rows.unjudged)
                {
                    if !seen.insert(hit.symbol_id.value()) {
                        continue;
                    }
                    lexical_pooled.push(item_from_search(config, &hit, excerpt_cap));
                }
            }
        }
        let lexical_ms = lexical_start.elapsed().as_millis();
        (lexical_pooled, lexical_doctrine, lexical_err, lexical_ms)
    };
    let semantic = || {
        let semantic_start = std::time::Instant::now();
        let mut semantic_pooled: Vec<Row> = Vec::new();
        let mut semantic_doctrine: Option<(bool, Vec<String>)> = None;
        let mut semantic_err: Option<String> = None;
        // Admission backstop: the picked absolute cosine cutoff (0.6,
        // shipped; re-pinned by the live sweep) filters the vector leg
        // before fusion. Relative admission (margin + rank floor) decides
        // entry first; this only removes what the margin already passed
        // but the cutoff refuses. No new constants, no new config keys.
        match facade.semantic_search_docs_gated(
            retrieval,
            depth,
            Some(config.semantic_search.threshold),
            None,
        ) {
            Ok(rows) => {
                semantic_doctrine = Some((rows.doctrine_abstained, rows.doctrine_reasons.clone()));
                let mut seen = std::collections::HashSet::new();
                for (symbol, _score) in rows
                    .kept
                    .into_iter()
                    .chain(rows.demoted)
                    .chain(rows.unjudged)
                {
                    if !seen.insert(symbol.id.value()) {
                        continue;
                    }
                    semantic_pooled.push(item_from_symbol(
                        config,
                        &symbol,
                        Vec::new(),
                        Vec::new(),
                        excerpt_cap,
                    ));
                }
            }
            Err(detail) => semantic_err = Some(detail.to_string()),
        }
        let semantic_ms = semantic_start.elapsed().as_millis();
        (
            semantic_pooled,
            semantic_doctrine,
            semantic_err,
            semantic_ms,
        )
    };
    let (
        (lexical_pooled, lexical_doctrine, lexical_err, lexical_ms),
        (semantic_pooled, semantic_doctrine, semantic_err, semantic_ms),
    ) = rayon::join(lexical, semantic);
    let lexical_fired = !lexical_pooled.is_empty();
    let semantic_fired = !semantic_pooled.is_empty();
    // Per-leg outcomes, one per attempted leg: empty, capped, faulted,
    // contributed, or skipped — never overwritten, accumulated as gaps.
    // Caps report known counts or an explicit lower bound when the store
    // stops before enumeration (limit reached means unknown remainder).
    if lexical_pooled.len() >= depth {
        evidence.gaps.push(Gap {
            kind: "recall-capped".to_string(),
            detail: format!(
                "lexical pool reached depth {depth}; served lower bound, remainder unknown"
            ),
        });
    }
    if semantic_pooled.len() >= depth {
        evidence.gaps.push(Gap {
            kind: "recall-capped".to_string(),
            detail: format!(
                "vector pool reached depth {depth}; served lower bound, remainder unknown"
            ),
        });
    }
    // Belt and braces: when a semantic index is loaded but the vector leg
    // contributes zero rows to this query, name the narrowing in place so it
    // stays visible even if the gate is relaxed later. Hermetic indexes with
    // no semantic object stay gap-free.
    if !semantic_fired && semantic_err.is_none() && facade.has_semantic_search() {
        evidence.gaps.push(Gap {
            kind: "vector-leg-empty".to_string(),
            detail: "vector rung contributed zero rows; answer serves from the lexical pool"
                .to_string(),
        });
    }
    if !lexical_fired && lexical_err.is_none() {
        evidence.gaps.push(Gap {
            kind: "lexical-leg-empty".to_string(),
            detail:
                "lexical rung contributed zero rows; answer serves from the vector pool or abstains"
                    .to_string(),
        });
    }
    // A vector fault behind a firing lexical leg is still a fault: the
    // fused pool is narrower than requested. Name it degraded rather
    // than swallowing it because lexical covered the answer.
    if lexical_fired && let Some(detail) = semantic_err.clone() {
        evidence.gaps.push(Gap {
            kind: "recall-degraded".to_string(),
            detail: format!("semantic recall unavailable behind lexical pool: {detail}"),
        });
    }
    // First round pins the audit; follow-up rounds append rows but keep
    // the record that shaped the first pool.
    if evidence.recall_audit.is_none() {
        let fired = if lexical_fired {
            Some(Rung::Precise)
        } else if semantic_fired {
            Some(Rung::Vector)
        } else {
            None
        };
        evidence.recall_audit = Some(RecallAudit {
            attempted: vec![Rung::Precise, Rung::Vector],
            fired,
            suppressed: Vec::new(),
        });
    }
    debug_emit(
        config.recall.debug_flow,
        "recall.ladder",
        query,
        &[
            ("lexical_rows", lexical_pooled.len().to_string()),
            ("semantic_rows", semantic_pooled.len().to_string()),
            (
                "served",
                if lexical_fired {
                    "lexical".to_string()
                } else if semantic_fired {
                    "semantic".to_string()
                } else {
                    "none".to_string()
                },
            ),
            ("lexical_ms", lexical_ms.to_string()),
            ("semantic_ms", semantic_ms.to_string()),
        ],
    );
    debug_emit(
        config.recall.debug_flow,
        "evidence.leg_pool",
        query,
        &[
            ("depth", depth.to_string()),
            (
                "lexical",
                lexical_pooled
                    .iter()
                    .take(8)
                    .map(|(item, _)| {
                        format!(
                            "{}#{}",
                            crate::query::citation_label(&item.file, &item.symbol),
                            item.symbol_id
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(","),
            ),
            (
                "semantic",
                semantic_pooled
                    .iter()
                    .take(8)
                    .map(|(item, _)| {
                        format!(
                            "{}#{}",
                            crate::query::citation_label(&item.file, &item.symbol),
                            item.symbol_id
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(","),
            ),
            (
                "per_leg",
                format!(
                    "lexical:{} semantic:{}",
                    if lexical_fired {
                        "fired"
                    } else if lexical_err.is_some() {
                        "fault"
                    } else {
                        "empty"
                    },
                    if semantic_fired {
                        "fired"
                    } else if semantic_err.is_some() {
                        "fault"
                    } else {
                        "empty"
                    },
                ),
            ),
        ],
    );
    if let Some(detail) = lexical_err {
        evidence.gaps.push(Gap {
            kind: "recall-degraded".to_string(),
            detail: format!("lexical recall unavailable: {detail}"),
        });
    }
    if lexical_fired {
        // Doctrine accumulates across legs, never overwrites: both legs
        // ran, both verdicts stay visible.
        if let Some((abstained, reasons)) = lexical_doctrine.clone() {
            let merged = merge_leg_doctrine(
                evidence.doctrine_abstained,
                &evidence.doctrine_reasons,
                abstained,
                &reasons,
            );
            evidence.doctrine_abstained = merged.0;
            evidence.doctrine_reasons = merged.1;
        }
        if let Some((abstained, reasons)) = semantic_doctrine.clone() {
            let merged = merge_leg_doctrine(
                evidence.doctrine_abstained,
                &evidence.doctrine_reasons,
                abstained,
                &reasons,
            );
            evidence.doctrine_abstained = merged.0;
            evidence.doctrine_reasons = merged.1;
        }
        // Fuse: the semantic attempt stops being record-only — every
        // row from either leg joins the pool, RRF-ordered, deduped by
        // identity with per-row leg tags. Rank-floor admission rides
        // inside `fuse_pools`; no second fuse, no new constant.
        let fused = fuse_pools(lexical_pooled, semantic_pooled);
        let rung = if semantic_fired { "fused" } else { "lexical" };
        serve(fused, rung);
        return;
    }
    if let Some((abstained, reasons)) = lexical_doctrine {
        let merged = merge_leg_doctrine(
            evidence.doctrine_abstained,
            &evidence.doctrine_reasons,
            abstained,
            &reasons,
        );
        evidence.doctrine_abstained = merged.0;
        evidence.doctrine_reasons = merged.1;
    }
    if let Some((abstained, reasons)) = semantic_doctrine {
        let merged = merge_leg_doctrine(
            evidence.doctrine_abstained,
            &evidence.doctrine_reasons,
            abstained,
            &reasons,
        );
        evidence.doctrine_abstained = merged.0;
        evidence.doctrine_reasons = merged.1;
    }
    if let Some(detail) = semantic_err {
        // Lexical ran dry, so the semantic outcome (even a failure)
        // is serving-relevant and keeps its named gap.
        evidence.gaps.push(Gap {
            kind: "recall-degraded".to_string(),
            detail: format!("semantic recall unavailable: {detail}"),
        });
        return;
    }
    if semantic_fired {
        serve(fuse_pools(Vec::new(), semantic_pooled), "semantic");
    }
}

/// One item from a lexical hit, verified against live bytes.
pub(crate) fn item_from_search(
    config: &Settings,
    hit: &crate::storage::tantivy::SearchResult,
    excerpt_cap: usize,
) -> (EvidenceItem, Citation) {
    let file = hit.file_path.clone();
    let kind = format!("{:?}", hit.kind);
    let root = config.workspace_root.as_deref();
    let live = live_bytes_for(root, &file);
    // Lexical hits carry their 1-indexed definition line; anchor there so
    // a signature surviving elsewhere cannot confirm this row.
    let (citation, gaps, freshness) = cite_row_anchored(
        &file,
        &hit.name,
        hit.symbol_id.value(),
        &kind,
        hit.signature.as_deref(),
        hit.doc_comment.as_deref(),
        live.as_deref(),
        Some(hit.line),
    );
    let excerpt = build_excerpt(
        hit.signature.as_deref(),
        hit.doc_comment.as_deref(),
        &[],
        &crate::query::citation_label(&file, &hit.name),
        excerpt_cap,
    );
    let item = EvidenceItem {
        file,
        symbol: hit.name.clone(),
        symbol_id: hit.symbol_id.value(),
        start_line: hit.line.saturating_sub(1),
        kind,
        signature: truncate_excerpt(hit.signature.as_deref().unwrap_or(""), EXPLAIN_ITEM_CHARS),
        doc: truncate_excerpt(hit.doc_comment.as_deref().unwrap_or(""), EXPLAIN_ITEM_CHARS),
        is_test: hit.is_test,
        visibility: hit.visibility,
        language_id: hit.language_id.clone(),
        callers: Vec::new(),
        callees: Vec::new(),
        gaps,
        freshness,
        judge: None,
        domain: row_domain(
            &hit.name,
            &hit.module_path,
            hit.doc_comment.as_deref().unwrap_or(""),
        ),
        excerpt,
        recall_rungs: Vec::new(),
        implements_arrival: false,
        fused_standing: 0,
        snippet: None,
        usage: Vec::new(),
    };
    (item, citation)
}

/// Orientation answers from the project card; code recall never runs.
pub(crate) fn collect_card(config: &Settings, evidence: &mut Evidence) {
    let root = workspace_dir(config.workspace_root.as_deref());
    let card = build_card(&root);
    // The card's own sources are the only citations an orientation answer
    // can make: prose over a card cites the files the card was read from.
    evidence.card_files = [card.readme.clone(), card.manifest.clone()]
        .into_iter()
        .flatten()
        .collect();
    evidence.gaps.extend(card.gaps.clone());
    evidence.domain = "general".to_string();
    evidence.answer_keys = vec![card.name.clone()];
    if card.freshness == Freshness::Stale {
        evidence.gaps.push(Gap {
            kind: "stale-excerpt".to_string(),
            detail: "project card differs from live files".to_string(),
        });
    }
    let (text, _) =
        crate::query::render_card_with_fences(&card, config.presentation.card_closed_fences);
    evidence.card_text = Some(text);
}
