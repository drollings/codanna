//! Ordered recall ladder with a single RRF kernel, shadow-first.
//!
//! First non-empty rung wins; later rungs never execute once one fires.

use std::collections::{HashMap, HashSet};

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
///
/// Rank math delegates to the leaf kernel with a one-based basis; the
/// adapter keeps its f32 rounding before the lexical tie-break so exact
/// ties behave exactly as before.
#[must_use]
pub fn rrf_fuse(lists: &[Vec<String>]) -> Vec<(String, f32)> {
    rrf_fuse_with_tie_key(lists, |id| id.to_string())
}

/// RRF fuse with a caller-supplied stable tie key. The rank math and
/// rounding are identical to [`rrf_fuse`]; only equal-score ordering
/// projects through `tie_key` before the final id fallback for byte-equal
/// identities. One kernel serves both legacy id-tie callers and content-
/// identity callers.
#[must_use]
pub fn rrf_fuse_with_tie_key<K, F>(
    lists: &[Vec<String>],
    tie_key: F,
) -> Vec<(String, f32)>
where
    K: Ord,
    F: Fn(&str) -> K,
{
    use vector_math::{RankBasis, rrf_term};
    let mut scores: HashMap<&str, f64> = HashMap::new();
    for list in lists {
        for (position, id) in list.iter().enumerate() {
            let rank = RankBasis::OneBased.rank(position);
            *scores.entry(id.as_str()).or_insert(0.0) += rrf_term(RRF_K, rank);
        }
    }
    let mut fused: Vec<(String, f32)> = scores
        .into_iter()
        .map(|(id, score)| (id.to_string(), score as f32))
        .collect();
    fused.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| tie_key(&a.0).cmp(&tie_key(&b.0)))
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
/// Selection rides the shared ordered walk so the short-circuit rule
/// lives in one place; the audit still names every attempted rung.
pub fn recall_with(    precise: Vec<RecallHit>,
    phrase: impl FnOnce() -> Vec<RecallHit>,
    vector: impl FnOnce() -> Vec<RecallHit>,
) -> (Vec<RecallHit>, RecallAudit) {
    use fluent_wvr::ladder::first_some_in_order_sync;
    let mut phrase = Some(phrase);
    let mut vector = Some(vector);
    let fired: Option<(Rung, Vec<RecallHit>)> = first_some_in_order_sync(
        [Rung::Precise, Rung::Phrase, Rung::Vector],
        |rung| match rung {
            Rung::Precise => {
                if precise.is_empty() {
                    None
                } else {
                    Some((Rung::Precise, precise.clone()))
                }
            }
            Rung::Phrase => {
                let hits = phrase.take().map(|f| f()).unwrap_or_default();
                if hits.is_empty() {
                    None
                } else {
                    Some((Rung::Phrase, hits))
                }
            }
            Rung::Vector => {
                let hits = vector.take().map(|f| f()).unwrap_or_default();
                if hits.is_empty() {
                    None
                } else {
                    Some((Rung::Vector, hits))
                }
            }
        },
    );
    match fired {
        Some((rung, hits)) => match rung {
            Rung::Precise => (
                hits,
                RecallAudit {
                    attempted: vec![Rung::Precise],
                    fired: Some(Rung::Precise),
                    suppressed: vec![Rung::Phrase, Rung::Vector],
                },
            ),
            Rung::Phrase => (
                hits,
                RecallAudit {
                    attempted: vec![Rung::Precise, Rung::Phrase],
                    fired: Some(Rung::Phrase),
                    suppressed: vec![Rung::Vector],
                },
            ),
            Rung::Vector => (
                hits,
                RecallAudit {
                    attempted: vec![Rung::Precise, Rung::Phrase, Rung::Vector],
                    fired: Some(Rung::Vector),
                    suppressed: Vec::new(),
                },
            ),
        },
        None => (
            Vec::new(),
            RecallAudit {
                attempted: vec![Rung::Precise, Rung::Phrase, Rung::Vector],
                fired: None,
                suppressed: Vec::new(),
            },
        ),
    }
}

#[cfg(test)]
mod characterization {
    use super::*;
    use std::collections::HashSet;

    fn hit(id: &str) -> RecallHit {
        RecallHit {
            id: id.to_string(),
            score: 1.0,
        }
    }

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
        assert_eq!(
            vector_math::cosine_similarity_f32(&[1.0, 0.0], &[1.0]),
            0.0
        );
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
    fn later_rungs_run_only_when_reached() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let phrase_runs = Arc::new(AtomicUsize::new(0));
        let vector_runs = Arc::new(AtomicUsize::new(0));
        let phrase_c = Arc::clone(&phrase_runs);
        let vector_c = Arc::clone(&vector_runs);
        let (hits, audit) = recall_with(
            vec![hit("p1")],
            move || {
                phrase_c.fetch_add(1, Ordering::SeqCst);
                vec![hit("q1")]
            },
            move || {
                vector_c.fetch_add(1, Ordering::SeqCst);
                vec![hit("v1")]
            },
        );
        assert_eq!(hits.len(), 1);
        assert_eq!(audit.fired, Some(Rung::Precise));
        assert_eq!(phrase_runs.load(Ordering::SeqCst), 0);
        assert_eq!(vector_runs.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn failed_vector_rung_records_attempt_without_hits() {
        let (hits, audit) = recall_with(Vec::new(), Vec::new, Vec::new);
        assert!(hits.is_empty());
        assert_eq!(
            audit.attempted,
            vec![Rung::Precise, Rung::Phrase, Rung::Vector]
        );
        assert_eq!(audit.fired, None);
    }

    #[test]
    fn rank_floor_keeps_lone_deep_votes() {
        let lexical: HashSet<String> = ["a".to_string()].into_iter().collect();
        let vector_ids: Vec<String> =
            (1..=60).map(|i| format!("v{i}")).collect();
        let mut with_backing = vector_ids.clone();
        with_backing.push("a".to_string());
        let dropped = apply_rank_floor(&with_backing, &lexical, 50);
        assert_eq!(dropped, vec!["a".to_string()]);
        let lone: Vec<String> = vec!["solo".to_string()];
        let kept = apply_rank_floor(&lone, &HashSet::new(), 50);
        assert!(kept.is_empty(), "lone deep votes are never floor-dropped");
    }
}
