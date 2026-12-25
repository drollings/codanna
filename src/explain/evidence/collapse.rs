//! Row identity and duplicate collapse.

use super::*;

/// Stable content identity of one row: file, symbol, kind, declaration
/// start line, signature, and doc. Same fields mean the same code whatever
/// mutable index id carried it; distinct overloads at different declaration
/// lines keep distinct identities. This is the single identity projection
/// used by tie ordering, duplicate collapse, fusion, and name supplements.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RowIdentity {
    pub file: String,
    pub symbol: String,
    pub kind: String,
    pub start_line: u32,
    pub signature: String,
    pub doc: String,
}

/// Build the shared content identity for one row.
#[must_use]
pub fn row_identity_key(item: &EvidenceItem) -> RowIdentity {
    RowIdentity {
        file: item.file.clone(),
        symbol: item.symbol.clone(),
        kind: item.kind.clone(),
        start_line: item.start_line,
        signature: item.signature.clone(),
        doc: item.doc.clone(),
    }
}

/// Collapse rows that are the same code under different index ids.
///
/// A stale index keeps the pre-edit row beside the post-edit one, so the
/// pool sees two ids for one definition: the judge scores it twice, and
/// resolution reads it as ambiguity. Folding them here keeps the first
/// occurrence (pool order), unions edges, and lets staleness win. Returns
/// the surviving rows with their citations in lockstep plus how many rows
/// folded away, which the caller reports instead of dropping silently.
pub fn collapse_rows(
    rows: Vec<(EvidenceItem, Citation)>,
) -> (Vec<(EvidenceItem, Citation)>, usize) {
    let mut out: Vec<(EvidenceItem, Citation)> = Vec::with_capacity(rows.len());
    let mut merged = 0usize;
    for (item, citation) in rows {
        let key = row_identity_key(&item);
        match out.iter().position(|kept| row_identity_key(&kept.0) == key) {
            Some(index) => {
                merged += 1;
                // Same content identity under a second index id: choose the
                // canonical survivor deterministically (lowest symbol id) so
                // pool insertion order cannot flip which citation survives,
                // then union edges and let staleness win.
                let old = out[index].clone();
                let (mut survivor, survivor_citation, other) = if item.symbol_id < old.0.symbol_id {
                    (item, citation, old.0)
                } else {
                    (old.0, old.1, item)
                };
                let mut callers = survivor.callers.clone();
                callers.extend(other.callers.iter().cloned());
                callers.sort();
                callers.dedup();
                survivor.callers = callers;
                let mut callees = survivor.callees.clone();
                callees.extend(other.callees.iter().cloned());
                callees.sort();
                callees.dedup();
                survivor.callees = callees;
                if other.freshness == Freshness::Stale {
                    survivor.freshness = Freshness::Stale;
                }
                out[index] = (survivor, survivor_citation);
            }
            None => out.push((item, citation)),
        }
    }
    (out, merged)
}

pub fn expand_graph(
    facade: &IndexFacade,
    config: &Settings,
    seeds: &[EvidenceItem],
    seen: &mut std::collections::HashSet<u32>,
    excerpt_cap: usize,
    rows: &mut Vec<(EvidenceItem, Citation)>,
) -> Vec<u32> {
    expand_graph_with_caps(
        facade,
        config,
        seeds,
        seen,
        excerpt_cap,
        rows,
        EXPLAIN_GRAPH_SEEDS,
        EXPLAIN_GRAPH_ROWS,
    )
}

/// Graph expansion under explicit seed/row caps (defaults reproduce the
/// historical constants exactly).
#[allow(clippy::too_many_arguments)]
pub fn expand_graph_with_caps(
    facade: &IndexFacade,
    config: &Settings,
    seeds: &[EvidenceItem],
    seen: &mut std::collections::HashSet<u32>,
    excerpt_cap: usize,
    rows: &mut Vec<(EvidenceItem, Citation)>,
    max_seeds: usize,
    max_rows: usize,
) -> Vec<u32> {
    use crate::relationship::RelationKind;
    let mut added = Vec::new();
    for seed in seeds.iter().take(max_seeds) {
        let Some(id) = crate::SymbolId::new(seed.symbol_id) else {
            continue;
        };
        let deps = facade.get_dependencies(id);
        let dents = facade.get_dependents(id);
        let lanes = [
            (
                true,
                dents
                    .get(&RelationKind::Implements)
                    .cloned()
                    .unwrap_or_default(),
            ),
            (
                false,
                dents.get(&RelationKind::Uses).cloned().unwrap_or_default(),
            ),
            (
                false,
                deps.get(&RelationKind::Defines)
                    .cloned()
                    .unwrap_or_default(),
            ),
            (
                false,
                deps.get(&RelationKind::Calls).cloned().unwrap_or_default(),
            ),
        ];
        for (is_implements, mut neighbors) in lanes {
            neighbors.sort_by_key(|symbol| symbol.id.value());
            for symbol in neighbors {
                if added.len() >= max_rows {
                    break;
                }
                if !seen.insert(symbol.id.value()) {
                    continue;
                }
                let (mut item, citation) =
                    item_from_symbol(config, &symbol, Vec::new(), Vec::new(), excerpt_cap);
                item.implements_arrival = is_implements;
                rows.push((item, citation));
                added.push(symbol.id.value());
            }
        }
    }
    added
}
