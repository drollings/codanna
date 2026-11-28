//! Ordered recall ladder with a single RRF kernel, shadow-first.
//!
//! First non-empty rung wins; later rungs never execute once one fires.

use std::collections::{HashMap, HashSet};

/// RRF rank constant shared by every fusion call site.
pub const RRF_K: f64 = 60.0;

/// Default deep-vector rank floor; tuned, never asserted, until measured.
pub const DEFAULT_VECTOR_RANK_FLOOR: usize = 50;

/// Ordered recall rungs, cheapest and most exact first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rung {
    /// Exact and fuzzy lexical matches.
    Precise,
    /// AND-of-terms phrase corroboration.
    Phrase,
    /// Vector similarity fallback.
    Vector,
}

/// One ranked hit; id comparison is exact, never fuzzy.
#[derive(Debug, Clone, PartialEq)]
pub struct RecallHit {
    /// Stable symbol identity.
    pub id: String,
    /// Ranking score in rung units.
    pub score: f32,
}

/// Which rungs ran, which one fired, which never executed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecallAudit {
    /// Rungs that executed, in order.
    pub attempted: Vec<Rung>,
    /// First rung with hits, if any.
    pub fired: Option<Rung>,
    /// Rungs suppressed by an earlier firing rung.
    pub suppressed: Vec<Rung>,
}

impl RecallAudit {
    /// True when every attempted rung ran dry.
    #[must_use]
    pub fn abstained(&self) -> bool {
        self.fired.is_none()
    }
}

/// RRF fuse over rank-ordered id lists; score-desc, id-asc, bitwise stable.
#[must_use]
pub fn rrf_fuse(lists: &[Vec<String>]) -> Vec<(String, f32)> {
    let mut scores: HashMap<&str, f64> = HashMap::new();
    for list in lists {
        for (index, id) in list.iter().enumerate() {
            let rank = index as f64 + 1.0;
            *scores.entry(id.as_str()).or_insert(0.0) += 1.0 / (RRF_K + rank);
        }
    }
    let mut fused: Vec<(String, f32)> = scores
        .into_iter()
        .map(|(id, score)| (id.to_string(), score as f32))
        .collect();
    fused.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.cmp(&b.0))
    });
    fused
}

/// Ids to drop: vector hits ranked beyond the floor with lexical backing.
///
/// Deep vector votes that already matched lexically are redundant; the
/// same vote alone stays decisive.
#[must_use]
pub fn apply_rank_floor(
    vector_ids_in_rank_order: &[String],
    lexical_ids: &HashSet<String>,
    floor: usize,
) -> Vec<String> {
    vector_ids_in_rank_order
        .iter()
        .enumerate()
        .filter(|(index, id)| index + 1 > floor && lexical_ids.contains(id.as_str()))
        .map(|(_, id)| id.clone())
        .collect()
}

/// First-non-empty-wins; later rungs never execute once one fires.
pub fn recall_with(
    precise: Vec<RecallHit>,
    phrase: impl FnOnce() -> Vec<RecallHit>,
    vector: impl FnOnce() -> Vec<RecallHit>,
) -> (Vec<RecallHit>, RecallAudit) {
    if !precise.is_empty() {
        return (
            precise,
            RecallAudit {
                attempted: vec![Rung::Precise],
                fired: Some(Rung::Precise),
                suppressed: vec![Rung::Phrase, Rung::Vector],
            },
        );
    }
    let phrase_hits = phrase();
    if !phrase_hits.is_empty() {
        return (
            phrase_hits,
            RecallAudit {
                attempted: vec![Rung::Precise, Rung::Phrase],
                fired: Some(Rung::Phrase),
                suppressed: vec![Rung::Vector],
            },
        );
    }
    let vector_hits = vector();
    let fired = if vector_hits.is_empty() {
        None
    } else {
        Some(Rung::Vector)
    };
    (
        vector_hits,
        RecallAudit {
            attempted: vec![Rung::Precise, Rung::Phrase, Rung::Vector],
            fired,
            suppressed: Vec::new(),
        },
    )
}
