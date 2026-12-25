//! Shared recall rung vocabulary and RRF fusion kernels.
//!
//! Serving fuses lexical and vector pools in
//! `explain/evidence/recall.rs :: fuse_pools`; this module owns the shared
//! rung labels and rank-fusion helpers used by the gate, evidence, and
//! evaluation paths.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

/// RRF rank constant shared by every fusion call site.
pub use vector_math::DEFAULT_RRF_K as RRF_K;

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
///
/// Rank math delegates to the leaf kernel with a one-based basis; the
/// adapter keeps its f32 rounding before the lexical tie-break so exact
/// ties behave exactly as before.
#[must_use]
pub fn rrf_fuse(lists: &[Vec<String>]) -> Vec<(String, f32)> {
    rrf_fuse_by(lists, String::cmp)
}

pub(crate) fn rrf_fuse_by<Id: Clone + Eq + Hash>(
    lists: &[Vec<Id>],
    compare_ids: impl Fn(&Id, &Id) -> Ordering,
) -> Vec<(Id, f32)> {
    use vector_math::{RankBasis, rrf_term};
    let mut scores: HashMap<&Id, f64> = HashMap::new();
    for list in lists {
        for (position, id) in list.iter().enumerate() {
            let rank = RankBasis::OneBased.rank(position);
            *scores.entry(id).or_insert(0.0) += rrf_term(RRF_K, rank);
        }
    }
    let mut fused: Vec<(Id, f32)> = scores
        .into_iter()
        .map(|(id, score)| (id.clone(), score as f32))
        .collect();
    fused.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| compare_ids(&a.0, &b.0)));
    fused
}

/// Ids to drop: vector hits ranked beyond the floor with lexical backing.
///
/// Deep vector votes that already matched lexically are redundant; the
/// same vote alone stays decisive.
pub(crate) fn rank_floor_ids<'a, Id: Eq + Hash>(
    vector_ids_in_rank_order: &'a [Id],
    lexical_ids: &'a HashSet<Id>,
    floor: usize,
) -> impl Iterator<Item = &'a Id> {
    vector_ids_in_rank_order
        .iter()
        .enumerate()
        .filter_map(move |(index, id)| {
            (index + 1 > floor && lexical_ids.contains(id)).then_some(id)
        })
}

#[cfg(test)]
mod characterization {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn fuse_empty_single_and_repeated_votes() {
        assert!(rrf_fuse(&[]).is_empty());
        assert!(rrf_fuse(&[vec![]]).is_empty());
        let single = rrf_fuse(&[vec!["a".to_string()]]);
        assert_eq!(single.len(), 1);
        let repeated = rrf_fuse(&[vec!["a".to_string()], vec!["a".to_string()]]);
        let single_score = single[0].1;
        assert!(repeated[0].1 > single_score, "repeated votes accumulate");
    }

    #[test]
    fn fuse_ties_break_by_id_with_string_order() {
        // "10" sorts before "2" as strings; the tie-break is lexical.
        let fused = rrf_fuse(&[vec!["2".to_string()], vec!["10".to_string()]]);
        assert_eq!(fused.len(), 2);
        assert!(fused[0].1 == fused[1].1, "symmetric single votes tie");
        assert_eq!(fused[0].0, "10");
        assert_eq!(fused[1].0, "2");
    }

    #[test]
    fn fuse_rounding_ties_break_lexically() {
        // Two very deep ranks differ in f64 but coincide after the f32
        // cast; the adapter tie-break then decides by id.
        let deep_a: Vec<String> = (0..2000).map(|i| format!("pad-a-{i}")).collect();
        let deep_b: Vec<String> = (0..2000).map(|i| format!("pad-b-{i}")).collect();
        let mut list_a = deep_a;
        list_a.push("alpha".to_string());
        let mut list_b = deep_b;
        list_b.push("beta".to_string());
        let fused = rrf_fuse(&[list_a, list_b]);
        let alpha = fused.iter().find(|(id, _)| id == "alpha").unwrap().1;
        let beta = fused.iter().find(|(id, _)| id == "beta").unwrap().1;
        assert_eq!(alpha, beta, "deep votes round to the same f32");
    }

    #[test]
    fn cosine_degenerate_inputs_read_as_zero() {
        assert_eq!(vector_math::cosine_similarity_f32(&[], &[]), 0.0);
        assert_eq!(vector_math::cosine_similarity_f32(&[1.0, 0.0], &[1.0]), 0.0);
        assert_eq!(
            vector_math::cosine_similarity_f32(&[0.0, 0.0], &[1.0, 0.0]),
            0.0
        );
    }

    #[test]
    fn truncate_zero_and_unicode_caps() {
        assert_eq!(common_core::string::truncate_chars("hello", 0), "");
        assert_eq!(common_core::string::truncate_chars("héllo", 2), "hé");
        assert_eq!(common_core::string::truncate_chars("hi", 10), "hi");
    }

    #[test]
    fn rank_floor_keeps_lone_deep_votes() {
        let lexical: HashSet<String> = ["a".to_string()].into_iter().collect();
        let vector_ids: Vec<String> = (1..=60).map(|i| format!("v{i}")).collect();
        let mut with_backing = vector_ids.clone();
        with_backing.push("a".to_string());
        let dropped: Vec<String> = rank_floor_ids(&with_backing, &lexical, 50)
            .cloned()
            .collect();
        assert_eq!(dropped, vec!["a".to_string()]);
        let lone: Vec<String> = vec!["solo".to_string()];
        let kept: Vec<String> = rank_floor_ids(&lone, &HashSet::new(), 50)
            .cloned()
            .collect();
        assert!(kept.is_empty(), "lone deep votes are never floor-dropped");
    }
}
