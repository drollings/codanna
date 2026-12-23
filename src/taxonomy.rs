//! Generated domain taxonomy sidecar.
//!
//! At index time (write path only), distinct identifier segments are
//! embedded once and clustered deterministically into a two-level tree
//! (roots, leaves) whose labels are the nearest segments to each
//! centroid. Roots carry a problem-domain facet (nearest capability
//! domain by term overlap, computed from the data) and
//! cross-references (roots and segments that co-occur across subjects).
//! The result is persisted as a versioned JSON sidecar next to the
//! index; serving reads it as a pure lookup — no model dials, no
//! schema change, and an absent sidecar simply disables the funnel.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Sidecar schema version.
pub const TAXONOMY_VERSION: u32 = 1;
/// Sidecar file name inside the index directory.
pub const TAXONOMY_FILE: &str = "taxonomy.json";

/// One root cluster of the generated tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaxRoot {
    pub id: usize,
    /// Nearest segments to the centroid (the root's keyword label).
    pub keywords: Vec<String>,
    /// Capability domain with the largest term overlap, when any.
    pub domain: Option<String>,
    /// Roots sharing symbol-name co-occurrence with this root.
    pub cross_refs: Vec<usize>,
}

/// One leaf cluster under a root.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaxLeaf {
    pub id: usize,
    pub root: usize,
    /// Nearest segments to the leaf centroid.
    pub keywords: Vec<String>,
}

/// Funnel path for one segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentPath {
    pub root: usize,
    pub leaf: usize,
    /// Other roots this segment co-occurs in (multi-subject segments).
    #[serde(default)]
    pub alt_roots: Vec<usize>,
}

/// The generated taxonomy sidecar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Taxonomy {
    pub version: u32,
    pub roots: Vec<TaxRoot>,
    pub leaves: Vec<TaxLeaf>,
    pub segments: BTreeMap<String, SegmentPath>,
}

impl Taxonomy {
    /// Load the sidecar from an index directory; `None` when absent or
    /// version-mismatched (the funnel is then simply absent).
    #[must_use]
    pub fn load(index_path: &Path) -> Option<Taxonomy> {
        let text = std::fs::read_to_string(index_path.join(TAXONOMY_FILE)).ok()?;
        let taxonomy: Taxonomy = serde_json::from_str(&text).ok()?;
        (taxonomy.version == TAXONOMY_VERSION).then_some(taxonomy)
    }

    /// Persist atomically (tmp + rename) next to the index.
    pub fn save(&self, index_path: &Path) -> Result<(), String> {
        let text =
            serde_json::to_string_pretty(self).map_err(|e| format!("taxonomy serialize: {e}"))?;
        let tmp = index_path.join(format!("{TAXONOMY_FILE}.tmp"));
        std::fs::write(&tmp, text).map_err(|e| format!("taxonomy write: {e}"))?;
        std::fs::rename(&tmp, index_path.join(TAXONOMY_FILE))
            .map_err(|e| format!("taxonomy rename: {e}"))?;
        Ok(())
    }

    /// Shared funnel depth between two segment paths: 2 for a shared
    /// leaf, 1 for a shared root (including cross-references), else 0.
    #[must_use]
    pub fn path_depth(a: &SegmentPath, b: &SegmentPath) -> u8 {
        if a.leaf == b.leaf {
            2
        } else if a.root == b.root || a.alt_roots.contains(&b.root) || b.alt_roots.contains(&a.root)
        {
            1
        } else {
            0
        }
    }

    /// Funnel fit (0..=2) of one row's symbol segments against the
    /// query segment paths.
    #[must_use]
    pub fn funnel_fit(&self, query_paths: &[SegmentPath], row_segments: &[String]) -> u8 {
        let mut best = 0u8;
        for segment in row_segments {
            let Some(row_path) = self.segments.get(segment) else {
                continue;
            };
            for query_path in query_paths {
                best = best.max(Self::path_depth(row_path, query_path));
                if best == 2 {
                    return 2;
                }
            }
        }
        best
    }
}

/// Inputs for one deterministic taxonomy build.
pub struct TaxonomyInputs<'a> {
    /// Distinct sorted segments and their embedding vectors (aligned).
    pub segments: &'a [String],
    pub vectors: &'a [Vec<f32>],
    /// Symbol names the segments were derived from (co-occurrence).
    pub symbol_names: &'a [String],
    /// Capability domains as (id, terms) for the problem-domain facet.
    pub capability_domains: &'a [(String, Vec<String>)],
}

fn normalize(vector: &[f32]) -> Vec<f32> {
    let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm <= 0.0 || !norm.is_finite() {
        return vec![0.0; vector.len()];
    }
    vector.iter().map(|v| v / norm).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Deterministic farthest-point centroid seeding: start from the most
/// frequent segment (ties broken alphabetically via sorted order),
/// then repeatedly take the point farthest from every chosen centroid.
fn farthest_point_init(vectors: &[Vec<f32>], frequencies: &[usize], k: usize) -> Vec<usize> {
    if vectors.is_empty() || k == 0 {
        return Vec::new();
    }
    let mut chosen: Vec<usize> = Vec::new();
    let first = (0..vectors.len())
        .max_by(|&a, &b| frequencies[a].cmp(&frequencies[b]).then_with(|| b.cmp(&a)))
        .unwrap_or(0);
    chosen.push(first);
    while chosen.len() < k.min(vectors.len()) {
        let mut best: Option<usize> = None;
        let mut best_distance = f32::NEG_INFINITY;
        for index in 0..vectors.len() {
            if chosen.contains(&index) {
                continue;
            }
            let min_distance = chosen
                .iter()
                .map(|&c| 1.0 - cosine(&vectors[index], &vectors[c]))
                .fold(f32::INFINITY, f32::min);
            if min_distance > best_distance {
                best_distance = min_distance;
                best = Some(index);
            }
        }
        match best {
            Some(index) => chosen.push(index),
            None => break,
        }
    }
    chosen
}

/// Lloyd iterations with cosine assignment; deterministic order and
/// lowest-index tie-breaking throughout.
fn lloyd(vectors: &[Vec<f32>], seeds: &[usize], iterations: usize) -> (Vec<Vec<f32>>, Vec<usize>) {
    if seeds.is_empty() {
        return (Vec::new(), vec![0; vectors.len()]);
    }
    let mut centroids: Vec<Vec<f32>> = seeds.iter().map(|&i| vectors[i].clone()).collect();
    let mut assignments = vec![0usize; vectors.len()];
    for _ in 0..iterations {
        for (index, vector) in vectors.iter().enumerate() {
            let mut best = 0usize;
            let mut best_sim = f32::NEG_INFINITY;
            for (c, centroid) in centroids.iter().enumerate() {
                let sim = cosine(vector, centroid);
                if sim > best_sim {
                    best_sim = sim;
                    best = c;
                }
            }
            assignments[index] = best;
        }
        let mut sums = vec![vec![0.0f32; vectors.first().map_or(0, Vec::len)]; centroids.len()];
        let mut counts = vec![0usize; centroids.len()];
        for (index, vector) in vectors.iter().enumerate() {
            let cluster = assignments[index];
            counts[cluster] += 1;
            for (sum, value) in sums[cluster].iter_mut().zip(vector) {
                *sum += *value;
            }
        }
        for (c, centroid) in centroids.iter_mut().enumerate() {
            if counts[c] > 0 {
                *centroid = normalize(&sums[c]);
            }
        }
    }
    (centroids, assignments)
}

fn nearest_keywords(
    centroid: &[f32],
    members: &[usize],
    vectors: &[Vec<f32>],
    segments: &[String],
    take: usize,
) -> Vec<String> {
    let mut scored: Vec<(f32, &String)> = members
        .iter()
        .map(|&i| (cosine(centroid, &vectors[i]), &segments[i]))
        .collect();
    // Highest similarity first; alphabetical on ties (segments are
    // sorted, so member order already breaks ties deterministically).
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    scored
        .into_iter()
        .take(take)
        .map(|(_, segment)| segment.clone())
        .collect()
}

/// Build the taxonomy deterministically from segment embeddings.
/// Same inputs always produce the identical tree.
#[must_use]
pub fn build_taxonomy_from_vectors(inputs: &TaxonomyInputs<'_>) -> Taxonomy {
    let segments = inputs.segments;
    let vectors: Vec<Vec<f32>> = inputs.vectors.iter().map(|v| normalize(v)).collect();
    if segments.is_empty() || vectors.len() != segments.len() {
        return Taxonomy {
            version: TAXONOMY_VERSION,
            roots: Vec::new(),
            leaves: Vec::new(),
            segments: BTreeMap::new(),
        };
    }
    // Segment frequencies over symbol names (co-occurrence source).
    let mut frequencies = vec![0usize; segments.len()];
    let segment_index: HashMap<&str, usize> = segments
        .iter()
        .enumerate()
        .map(|(i, segment)| (segment.as_str(), i))
        .collect();
    let mut symbol_segment_indices: Vec<Vec<usize>> = Vec::with_capacity(inputs.symbol_names.len());
    for name in inputs.symbol_names {
        let mut indices: Vec<usize> = crate::query::split_identifier_segments(name)
            .iter()
            .filter_map(|segment| segment_index.get(segment.as_str()).copied())
            .collect();
        indices.sort_unstable();
        indices.dedup();
        for &index in &indices {
            frequencies[index] += 1;
        }
        symbol_segment_indices.push(indices);
    }

    let root_count = ((segments.len() as f64).sqrt() / 3.0).clamp(8.0, 32.0) as usize;
    let root_count = root_count.min(segments.len());
    let root_seeds = farthest_point_init(&vectors, &frequencies, root_count);
    let (root_centroids, root_assignments) = lloyd(&vectors, &root_seeds, 25);

    // Leaves within each root.
    let mut leaves: Vec<TaxLeaf> = Vec::new();
    let mut leaf_assignments = vec![0usize; segments.len()];
    for root in 0..root_centroids.len() {
        let members: Vec<usize> = (0..segments.len())
            .filter(|&i| root_assignments[i] == root)
            .collect();
        if members.is_empty() {
            continue;
        }
        let leaf_count = (members.len() / 20).clamp(1, 8).min(members.len());
        let member_vectors: Vec<Vec<f32>> = members.iter().map(|&i| vectors[i].clone()).collect();
        let member_frequencies: Vec<usize> = members.iter().map(|&i| frequencies[i]).collect();
        let leaf_seeds = farthest_point_init(&member_vectors, &member_frequencies, leaf_count);
        let (leaf_centroids, member_assignments) = lloyd(&member_vectors, &leaf_seeds, 25);
        for (local, centroid) in leaf_centroids.iter().enumerate() {
            let local_members: Vec<usize> = members
                .iter()
                .enumerate()
                .filter(|(pos, _)| member_assignments[*pos] == local)
                .map(|(_, &global)| global)
                .collect();
            if local_members.is_empty() {
                continue;
            }
            let leaf_id = leaves.len();
            for &global in &local_members {
                leaf_assignments[global] = leaf_id;
            }
            leaves.push(TaxLeaf {
                id: leaf_id,
                root,
                keywords: nearest_keywords(centroid, &local_members, &vectors, segments, 3),
            });
        }
    }

    // Cross-references from symbol-name co-occurrence.
    let mut root_pair_counts: HashMap<(usize, usize), usize> = HashMap::new();
    let mut segment_alt_counts: Vec<HashMap<usize, usize>> = vec![HashMap::new(); segments.len()];
    for indices in &symbol_segment_indices {
        let mut roots_in_symbol: BTreeSet<usize> = BTreeSet::new();
        for &index in indices {
            roots_in_symbol.insert(root_assignments[index]);
        }
        let roots_vec: Vec<usize> = roots_in_symbol.iter().copied().collect();
        for (a, &root_a) in roots_vec.iter().enumerate() {
            for &root_b in &roots_vec[a + 1..] {
                *root_pair_counts.entry((root_a, root_b)).or_insert(0) += 1;
            }
        }
        for &index in indices {
            let own_root = root_assignments[index];
            for &other in indices {
                let other_root = root_assignments[other];
                if other_root != own_root {
                    *segment_alt_counts[index].entry(other_root).or_insert(0) += 1;
                }
            }
        }
    }

    let mut roots: Vec<TaxRoot> = Vec::with_capacity(root_centroids.len());
    for (root, centroid) in root_centroids.iter().enumerate() {
        let members: Vec<usize> = (0..segments.len())
            .filter(|&i| root_assignments[i] == root)
            .collect();
        let keywords = nearest_keywords(centroid, &members, &vectors, segments, 3);
        // Problem-domain facet: capability domain whose terms overlap
        // this root's member segments the most.
        let member_set: HashSet<&str> = members.iter().map(|&i| segments[i].as_str()).collect();
        let mut best_domain: Option<(usize, String)> = None;
        for (domain_id, terms) in inputs.capability_domains {
            let overlap = terms
                .iter()
                .filter(|term| member_set.contains(term.as_str()))
                .count();
            if overlap > 0 && best_domain.as_ref().is_none_or(|(best, _)| overlap > *best) {
                best_domain = Some((overlap, domain_id.clone()));
            }
        }
        let mut cross: Vec<(usize, usize)> = root_pair_counts
            .iter()
            .filter(|(pair, _)| pair.0 == root || pair.1 == root)
            .map(|(&(a, b), &count)| (if a == root { b } else { a }, count))
            .filter(|&(_, count)| count >= 3)
            .collect();
        cross.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cross.truncate(3);
        roots.push(TaxRoot {
            id: root,
            keywords,
            domain: best_domain.map(|(_, id)| id),
            cross_refs: cross.into_iter().map(|(other, _)| other).collect(),
        });
    }

    let mut segment_paths: BTreeMap<String, SegmentPath> = BTreeMap::new();
    for (index, segment) in segments.iter().enumerate() {
        let mut alts: Vec<(usize, usize)> = segment_alt_counts[index]
            .iter()
            .filter(|&(_, count)| *count >= 3)
            .map(|(&root, &count)| (root, count))
            .collect();
        alts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        alts.truncate(2);
        segment_paths.insert(
            segment.clone(),
            SegmentPath {
                root: root_assignments[index],
                leaf: leaf_assignments[index],
                alt_roots: alts.into_iter().map(|(root, _)| root).collect(),
            },
        );
    }

    Taxonomy {
        version: TAXONOMY_VERSION,
        roots,
        leaves,
        segments: segment_paths,
    }
}

/// Collect distinct segments from indexed symbol names.
#[must_use]
pub fn collect_segments(symbol_names: &[String]) -> Vec<String> {
    let mut set: BTreeSet<String> = BTreeSet::new();
    for name in symbol_names {
        for segment in crate::query::split_identifier_segments(name) {
            if segment.chars().count() >= 3 {
                set.insert(segment);
            }
        }
    }
    set.into_iter().collect()
}

/// Generate and persist the taxonomy sidecar for an index being built.
/// Write-path only: embeds segments via the configured embedding
/// backend; failures degrade to an error the caller reports as a
/// warning (the code index itself is already saved by then).
pub fn generate_for_index(
    settings: &crate::config::Settings,
    facade: &crate::indexing::IndexFacade,
) -> Result<Taxonomy, String> {
    let mut names: Vec<String> = Vec::new();
    facade
        .for_each_symbol(|symbol| {
            names.push(symbol.name.to_string());
            Ok::<(), crate::storage::StorageError>(())
        })
        .map_err(|e| format!("taxonomy symbol scan: {e}"))?;
    let segments = collect_segments(&names);
    if segments.is_empty() {
        return Err("taxonomy: no segments found in indexed symbols".to_string());
    }
    let stamp = facade.get_semantic_metadata();
    let source = crate::semantic::resolve_embedding_source(settings, stamp.as_ref())?;
    let backend = crate::semantic::build_from_source(&source, settings, stamp.as_ref())
        .map_err(|e| format!("taxonomy embedding backend: {e}"))?;
    let items: Vec<(crate::SymbolId, &str, &str)> = segments
        .iter()
        .enumerate()
        .map(|(i, segment)| {
            (
                crate::SymbolId::new(u32::try_from(i + 1).unwrap_or(u32::MAX))
                    .unwrap_or(crate::SymbolId(0)),
                segment.as_str(),
                "",
            )
        })
        .collect();
    let embedded = backend
        .embed_parallel(&items)
        .map_err(|e| format!("taxonomy embed: {e}"))?;
    let mut by_id: HashMap<u32, Vec<f32>> = embedded
        .into_iter()
        .map(|(id, vector, _)| (id.value(), vector))
        .collect();
    let mut aligned: Vec<Vec<f32>> = Vec::with_capacity(segments.len());
    for (i, _) in segments.iter().enumerate() {
        let key = u32::try_from(i + 1).unwrap_or(u32::MAX);
        aligned.push(by_id.remove(&key).unwrap_or_default());
    }
    let table = crate::query::capability_table();
    let domains: Vec<(String, Vec<String>)> = table
        .domains
        .iter()
        .map(|domain| (domain.id.clone(), domain.terms.clone()))
        .collect();
    let taxonomy = build_taxonomy_from_vectors(&TaxonomyInputs {
        segments: &segments,
        vectors: &aligned,
        symbol_names: &names,
        capability_domains: &domains,
    });
    taxonomy.save(&settings.index_path)?;
    Ok(taxonomy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Vec<String>, Vec<Vec<f32>>, Vec<String>) {
        // Two tight groups: retrieval-ish and storage-ish segments.
        let segments: Vec<String> = [
            "search", "query", "index", "rank", "token", "store", "persist", "segment", "disk",
            "vector",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let vectors = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.9, 0.1, 0.0],
            vec![0.8, 0.2, 0.0],
            vec![1.0, 0.1, 0.1],
            vec![0.7, 0.3, 0.0],
            vec![0.0, 0.1, 1.0],
            vec![0.1, 0.0, 0.9],
            vec![0.0, 0.2, 0.8],
            vec![0.1, 0.1, 1.0],
            vec![0.2, 0.0, 0.9],
        ];
        let names: Vec<String> = vec![
            "search_query_index".to_string(),
            "rank_token_query".to_string(),
            "store_persist_segment".to_string(),
            "disk_vector_store".to_string(),
            "search_store_bridge".to_string(),
            "search_store_link".to_string(),
            "store_search_join".to_string(),
        ];
        (segments, vectors, names)
    }

    #[test]
    fn build_is_deterministic_and_groups_related_segments() {
        let (segments, vectors, names) = fixture();
        let domains = vec![
            (
                "search".to_string(),
                vec!["search".to_string(), "query".to_string()],
            ),
            (
                "storage".to_string(),
                vec!["store".to_string(), "disk".to_string()],
            ),
        ];
        let inputs = TaxonomyInputs {
            segments: &segments,
            vectors: &vectors,
            symbol_names: &names,
            capability_domains: &domains,
        };
        let first = build_taxonomy_from_vectors(&inputs);
        let second = build_taxonomy_from_vectors(&inputs);
        assert_eq!(first, second, "same inputs produce the identical tree");
        assert!(!first.roots.is_empty() && !first.leaves.is_empty());
        let search_path = &first.segments["search"];
        let store_path = &first.segments["store"];
        assert_ne!(
            search_path.root, store_path.root,
            "unrelated segment groups land in different roots: {first:?}"
        );
        // Bridge segment co-occurs across roots: cross-references exist.
        let bridge = &first.segments["search"];
        let _ = bridge;
        assert!(
            first.roots.iter().any(|root| !root.cross_refs.is_empty()),
            "co-occurring roots carry cross-references"
        );
        assert!(
            first.roots.iter().any(|root| root.domain.is_some()),
            "roots carry a problem-domain facet when terms overlap"
        );
    }

    #[test]
    fn funnel_depth_orders_leaf_over_root_over_unrelated() {
        let a = SegmentPath {
            root: 0,
            leaf: 0,
            alt_roots: vec![],
        };
        let same_leaf = SegmentPath {
            root: 0,
            leaf: 0,
            alt_roots: vec![],
        };
        let same_root = SegmentPath {
            root: 0,
            leaf: 1,
            alt_roots: vec![],
        };
        let crossed = SegmentPath {
            root: 1,
            leaf: 2,
            alt_roots: vec![0],
        };
        let unrelated = SegmentPath {
            root: 1,
            leaf: 2,
            alt_roots: vec![],
        };
        assert_eq!(Taxonomy::path_depth(&a, &same_leaf), 2);
        assert_eq!(Taxonomy::path_depth(&a, &same_root), 1);
        assert_eq!(Taxonomy::path_depth(&a, &crossed), 1);
        assert_eq!(Taxonomy::path_depth(&a, &unrelated), 0);
    }
}
