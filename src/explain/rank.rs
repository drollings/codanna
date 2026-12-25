//! Pure task-value ranking projection for recall pools.
//!
//! Two axes stay separate: task-value features derived from query structure
//! and row/code evidence, and advisory producer labels (`judge_tier`) that
//! never leak into the task-value stage. Ordering is a staged lexicographic
//! key rather than a weighted sum, so each feature's intent is inspectable.

use std::collections::{HashMap, HashSet};

use crate::explain::adapter::analysis::TargetNature;
use crate::query::{
    GroundedHit, Intent, Operation, QueryContent, Subject, classify, interpret_structure,
    is_generic_structural_term, is_generic_subject_term, query_term_groups, text_token_forms,
    tokens_with_camel_subtokens, whole_token_match,
};

use super::evidence::{EvidenceItem, is_definition_kind, row_identity_key};

/// Query structure used by the task-value projection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryShape {
    /// Closed routing intent.
    pub intent: Intent,
    /// Structured operation.
    pub operation: Operation,
    /// Structured subject terms (empty for unresolved/legacy callers).
    pub subject_terms: Vec<String>,
    /// Shared ordering terms for the row.
    pub terms: Vec<String>,
    /// Content terms before stem/case expansion (action frames stripped).
    pub content_terms: Vec<String>,
    /// Query capability domains, most specific first.
    pub domains: Vec<String>,
    /// Whether stored `is_test` attribution participates in ranking.
    pub is_test_attribution: bool,
}

impl QueryShape {
    /// Build from the shared routing/structured projection.
    #[must_use]
    pub fn from_query(query: &str, terms: &[String]) -> Self {
        let parsed = interpret_structure(query);
        let subject_terms = match parsed.subject {
            Subject::Exact(name) => vec![name.to_lowercase()],
            Subject::Descriptive(terms) => terms,
            Subject::Unresolved => Vec::new(),
        };
        let domains = crate::query::capability_of_query(
            crate::query::capability_table(),
            &crate::query::significant_terms(query),
        )
        .into_iter()
        .map(|(id, _)| id)
        .collect();
        Self {
            intent: classify(query).intent,
            operation: parsed.operation,
            subject_terms,
            terms: terms.to_vec(),
            content_terms: terms.to_vec(),
            domains,
            is_test_attribution: false,
        }
    }

    /// Enable stored test attribution for this shape (gated ranking path).
    #[must_use]
    pub fn with_is_test_attribution(mut self, enabled: bool) -> Self {
        self.is_test_attribution = enabled;
        self
    }

    /// Build from the shared query-content projection: focused text,
    /// action-frame-stripped content terms, capability domains over those
    /// content terms, and the shared structured interpretation.
    #[must_use]
    pub fn from_content(content: &QueryContent) -> Self {
        let terms = super::evidence::order_terms_from_content(content);
        let parsed = interpret_structure(&content.focused);
        let subject_terms = match parsed.subject {
            Subject::Exact(name) => vec![name.to_lowercase()],
            Subject::Descriptive(terms) => terms,
            Subject::Unresolved => Vec::new(),
        };
        let domains = crate::query::capability_of_query(
            crate::query::capability_table(),
            &content.content_terms,
        )
        .into_iter()
        .map(|(id, _)| id)
        .collect();
        Self {
            intent: classify(&content.focused).intent,
            operation: parsed.operation,
            subject_terms,
            terms,
            content_terms: content.content_terms.clone(),
            domains,
            is_test_attribution: false,
        }
    }

    /// Compatibility shape for callers without query structure: operation
    /// unknown, no subject witness, legacy definition-kind behavior.
    #[must_use]
    pub fn legacy(terms: &[String]) -> Self {
        Self {
            intent: Intent::Unknown,
            operation: Operation::Unknown,
            subject_terms: Vec::new(),
            terms: terms.to_vec(),
            content_terms: terms.to_vec(),
            domains: Vec::new(),
            is_test_attribution: false,
        }
    }

    /// Shape with explicit structured fields used by focused tests.
    #[must_use]
    pub fn explicit(
        intent: Intent,
        operation: Operation,
        subject_terms: Vec<String>,
        terms: Vec<String>,
    ) -> Self {
        Self {
            intent,
            operation,
            subject_terms,
            content_terms: terms.clone(),
            terms,
            domains: Vec::new(),
            is_test_attribution: false,
        }
    }
}

/// Task-value row features; no producer-confidence or judge fields here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TaskValueFeatures {
    /// Contentful row (signature or doc text).
    pub contentful: u8,
    /// Incoming-implements arrival lane.
    pub implements_arrival: u8,
    /// Number of structured subject terms named by the row.
    pub subject_matches: usize,
    /// Row path names a subject term (location witness).
    pub path_witness: u8,
    /// Row capability domain matches the query domain.
    pub domain_witness: u8,
    /// Whole-word grounded query atoms.
    pub grounded_atoms: usize,
    /// Caller/callee/call-site edge names ground the query or subject.
    pub edge_witness: u8,
    /// Operation/intent-appropriate symbol kind tier.
    pub operation_fit: u8,
    /// Production path outranks fixture/test paths.
    pub production: u8,
    /// Candidate tiered subject witness: 3 name, 2 edge/usage,
    /// 1 signature/doc, 0 none. Used only by candidate comparisons.
    pub subject_tier: u8,
    /// Candidate count of non-generic subject terms named by the symbol.
    pub name_subject_matches: usize,
    /// Candidate count of non-generic subject terms named by edges/usage.
    pub edge_subject_matches: usize,
    /// Candidate count of non-generic subject terms named by signature/doc.
    pub signature_doc_subject_matches: usize,
    /// Domain-guarded file-path ownership witness for candidate comparisons.
    pub domain_guarded_path_witness: u8,
    /// Rank-local pool-weighted grounded group sum: distinct from the shared
    /// whole-word coverage measure. Weights are deterministic bounded integers derived from
    /// prepared-pool document frequency (neutral for empty/all-shared pools).
    pub weighted_coverage: i64,
    /// Target-nature fit over query Operation/Intent and row
    /// kind/location/name-shape metadata (reuses the analyst `TargetNature`
    /// vocabulary).
    pub target_nature_fit: u8,
    /// Candidate late pool-concentration/distinctness fit derived from the
    /// prepared pool's per-file and per-primary-domain row counts. Higher is
    /// less crowded. Used only by candidate comparisons.
    pub pool_concentration_fit: u8,
    /// Candidate conceptual-question demotion fit: production definition
    /// rows score highest; test/fixture/generated locations and
    /// field/parameter rows score lower for conceptual targets only.
    /// Excluded from the ordered [`TaskValueKey`] projection.
    pub conceptual_demotion_fit: u8,
    /// Candidate dominant-file fit: rows from the pool's dominant file
    /// (at least [`DOMINANT_FILE_MULTIPLIER`] times the runner-up file's
    /// row count) score highest. Excluded from the ordered projection.
    pub dominant_file_fit: u8,
    /// Candidate cluster-concentration fit: pooled rows co-located in
    /// the same file and graph-linked (caller/callee/usage names) to
    /// other pooled rows score higher. Excluded from the ordered
    /// [`TaskValueKey`] projection.
    pub cluster_fit: u8,
}

/// Maximum cluster-concentration fit.
pub const CLUSTER_FIT_MAX: u8 = 3;

/// Maximum dominant-file fit (row is in the dominant file, or no file
/// dominates); non-dominant rows score one less when a dominant file
/// exists.
pub const DOMINANT_FILE_FIT_MAX: u8 = 2;

/// Staged lexicographic task-value key; earlier stages dominate later ones.
/// One fixed feature order serves every caller; producer judge labels stay
/// in the trailing [`RankKey`] tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskValueKey {
    pub contentful: u8,
    pub implements_arrival: u8,
    pub subject_matches: usize,
    pub path_witness: u8,
    pub domain_witness: u8,
    pub grounded_atoms: usize,
    pub weighted_coverage: i64,
    pub edge_witness: u8,
    pub target_nature_fit: u8,
    pub production: u8,
}

/// Ordered task-value stages: earlier stages dominate later ones. One fixed
/// projection feeds both the native key comparison and the adapter key so
/// the two can never drift apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankStage {
    Contentful,
    ImplementsArrival,
    SubjectMatches,
    PathWitness,
    DomainWitness,
    GroundedAtoms,
    EdgeWitness,
    TargetNatureFit,
    Production,
    WeightedCoverage,
}

/// The single ordered list of task-value stages.
pub const RANK_STAGES: [RankStage; 10] = [
    RankStage::Contentful,
    RankStage::ImplementsArrival,
    RankStage::SubjectMatches,
    RankStage::PathWitness,
    RankStage::DomainWitness,
    RankStage::GroundedAtoms,
    RankStage::EdgeWitness,
    RankStage::TargetNatureFit,
    RankStage::Production,
    RankStage::WeightedCoverage,
];

impl RankStage {
    /// Numeric value of this stage for one key.
    #[must_use]
    pub fn value(self, key: &TaskValueKey) -> i64 {
        match self {
            Self::Contentful => i64::from(key.contentful),
            Self::ImplementsArrival => i64::from(key.implements_arrival),
            Self::SubjectMatches => key.subject_matches as i64,
            Self::PathWitness => i64::from(key.path_witness),
            Self::DomainWitness => i64::from(key.domain_witness),
            Self::GroundedAtoms => key.grounded_atoms as i64,
            Self::EdgeWitness => i64::from(key.edge_witness),
            Self::TargetNatureFit => i64::from(key.target_nature_fit),
            Self::Production => i64::from(key.production),
            Self::WeightedCoverage => key.weighted_coverage,
        }
    }
}

impl TaskValueKey {
    /// Build a key from shared feature values.
    #[must_use]
    pub fn from_features(features: TaskValueFeatures) -> Self {
        Self {
            contentful: features.contentful,
            implements_arrival: features.implements_arrival,
            subject_matches: features.subject_matches,
            path_witness: features.path_witness,
            domain_witness: features.domain_witness,
            grounded_atoms: features.grounded_atoms,
            weighted_coverage: features.weighted_coverage,
            edge_witness: features.edge_witness,
            target_nature_fit: features.target_nature_fit,
            production: features.production,
        }
    }

    /// Ordered numeric stage values; the one projection shared with the
    /// adapter's key policy.
    #[must_use]
    pub fn ordered_values(&self) -> Vec<i64> {
        RANK_STAGES.iter().map(|stage| stage.value(self)).collect()
    }

    fn cmp_stages(&self, other: &Self) -> std::cmp::Ordering {
        self.ordered_values().cmp(&other.ordered_values())
    }
}

impl PartialOrd for TaskValueKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TaskValueKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp_stages(other)
    }
}

impl From<TaskValueFeatures> for TaskValueKey {
    fn from(features: TaskValueFeatures) -> Self {
        Self::from_features(features)
    }
}

/// Complete rank key: task-value stage first, separate advisory judge stage
/// trailing so a model label never decides a task-value comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RankKey {
    pub task: TaskValueKey,
    pub judge_tier: u8,
}

/// Bounded integer specificity constants for rank-local pool weighting.
/// Rare query term groups approach `MAX`; common/shared groups stay at least
/// `MIN`; empty, single-row, and all-shared pools use `NEUTRAL`.
pub const POOL_SPECIFICITY_MIN: i64 = 1;
pub const POOL_SPECIFICITY_MAX: i64 = 8;
pub const POOL_SPECIFICITY_NEUTRAL: i64 = 4;

/// File/domain crowding heuristic constants for the candidate late rank
/// stage (task-value heuristic, never producer confidence). A row loses one
/// fit point for each repeated slot in its file (bounded at two) and one for
/// a primary capability domain holding at least the domain trigger; the
/// stage is excluded from the default key until calibrated.
pub const POOL_CONCENTRATION_TRIGGER: usize = 2;
pub const POOL_CONCENTRATION_DOMAIN_TRIGGER: usize = 4;
pub const POOL_CONCENTRATION_MAX: u8 = 3;

/// Random-walk-with-restart mass over pooled rows using true graph
/// adjacency by symbol id (undirected closure, alpha 0.25, 25
/// iterations, dangling mass redistributed uniformly).
fn random_walk_restart_ids(
    descriptors: &[(super::evidence::RowIdentity, Vec<String>, usize, u32)],
    adjacency: &HashMap<u32, HashSet<u32>>,
) -> (HashMap<super::evidence::RowIdentity, f64>, f64) {
    let nodes = descriptors.len();
    if nodes <= 1 {
        return (HashMap::new(), 0.0);
    }
    let mut id_to_indices: HashMap<u32, Vec<usize>> = HashMap::new();
    for (index, (_, _, _, symbol_id)) in descriptors.iter().enumerate() {
        id_to_indices.entry(*symbol_id).or_default().push(index);
    }
    let mut neighbors: Vec<HashSet<usize>> = vec![HashSet::new(); nodes];
    for (index, (_, _, _, symbol_id)) in descriptors.iter().enumerate() {
        if let Some(linked_ids) = adjacency.get(symbol_id) {
            for linked in linked_ids {
                if let Some(targets) = id_to_indices.get(linked) {
                    for &target in targets {
                        if target != index {
                            neighbors[index].insert(target);
                            neighbors[target].insert(index);
                        }
                    }
                }
            }
        }
    }
    let degrees: Vec<usize> = neighbors.iter().map(HashSet::len).collect();
    let uniform = 1.0 / nodes as f64;
    let mut mass = vec![uniform; nodes];
    for _ in 0..25 {
        let dangling: f64 = mass
            .iter()
            .zip(&degrees)
            .filter(|(_, degree)| **degree == 0)
            .map(|(value, _)| *value)
            .sum();
        let mut next = vec![0.25 * uniform + 0.75 * dangling * uniform; nodes];
        for (index, links) in neighbors.iter().enumerate() {
            for &neighbor in links {
                next[index] += 0.75 * mass[neighbor] / degrees[neighbor] as f64;
            }
        }
        mass = next;
    }
    let max_mass = mass.iter().copied().fold(0.0f64, f64::max);
    let keyed = descriptors
        .iter()
        .map(|(identity, _, _, _)| identity.clone())
        .zip(mass)
        .collect();
    (keyed, max_mass)
}

/// Shared cluster tier table over (edge links to pooled rows, file
/// mates): two or more links (or one link plus two mates) earn the top
/// tier; a lone link or three mates earn the middle tier; any mate (or
/// the middle conditions) earns the low tier; otherwise zero.
fn cluster_tier(edge_links: usize, file_mates: usize) -> u8 {
    if edge_links >= 2 || (edge_links == 1 && file_mates >= 2) {
        CLUSTER_FIT_MAX
    } else if edge_links == 1 || file_mates >= 3 {
        CLUSTER_FIT_MAX - 1
    } else if file_mates >= 1 {
        1
    } else {
        0
    }
}

/// Random-walk-with-restart mass over the pooled name-link graph:
/// parameters mirror the explore-style walk (restart alpha 0.25 toward
/// uniform, 25 power iterations, undirected adjacency, dangling mass
/// redistributed uniformly). Returns per-row mass keyed by content
/// identity plus the pool maximum. Pure over construction descriptors.
fn random_walk_restart_tiers(
    descriptors: &[(super::evidence::RowIdentity, Vec<String>, usize, u32)],
    pooled_names: &HashSet<String>,
) -> (HashMap<super::evidence::RowIdentity, f64>, f64) {
    let nodes = descriptors.len();
    if nodes <= 1 {
        return (HashMap::new(), 0.0);
    }
    let mut name_to_indices: HashMap<String, Vec<usize>> = HashMap::new();
    for (index, (identity, _, _, _)) in descriptors.iter().enumerate() {
        name_to_indices
            .entry(identity.symbol.to_lowercase())
            .or_default()
            .push(index);
    }
    let mut adjacency: Vec<HashSet<usize>> = vec![HashSet::new(); nodes];
    for (index, (_, links, _, _)) in descriptors.iter().enumerate() {
        for link in links {
            if pooled_names.contains(link)
                && let Some(targets) = name_to_indices.get(link.as_str())
            {
                for &target in targets {
                    if target != index {
                        adjacency[index].insert(target);
                        adjacency[target].insert(index);
                    }
                }
            }
        }
    }
    let degrees: Vec<usize> = adjacency.iter().map(HashSet::len).collect();
    let uniform = 1.0 / nodes as f64;
    let mut mass = vec![uniform; nodes];
    for _ in 0..25 {
        let dangling: f64 = mass
            .iter()
            .zip(&degrees)
            .filter(|(_, degree)| **degree == 0)
            .map(|(value, _)| *value)
            .sum();
        let mut next = vec![0.25 * uniform + 0.75 * dangling * uniform; nodes];
        for (index, neighbors) in adjacency.iter().enumerate() {
            for &neighbor in neighbors {
                next[index] += 0.75 * mass[neighbor] / degrees[neighbor] as f64;
            }
        }
        mass = next;
    }
    let max_mass = mass.iter().copied().fold(0.0f64, f64::max);
    let keyed = descriptors
        .iter()
        .map(|(identity, _, _, _)| identity.clone())
        .zip(mass)
        .collect();
    (keyed, max_mass)
}

fn pool_concentration_fit_values(file_count: usize, domain_count: usize) -> u8 {
    let file_pressure = file_count
        .saturating_sub(POOL_CONCENTRATION_TRIGGER - 1)
        .min(2) as u8;
    let domain_pressure = u8::from(domain_count >= POOL_CONCENTRATION_DOMAIN_TRIGGER);
    POOL_CONCENTRATION_MAX.saturating_sub(file_pressure + domain_pressure)
}

fn specificity_weight(document_frequency: usize, total_rows: usize) -> i64 {
    if total_rows <= 1 || document_frequency >= total_rows {
        return POOL_SPECIFICITY_NEUTRAL;
    }
    if document_frequency == 0 {
        return POOL_SPECIFICITY_MAX;
    }
    let span = POOL_SPECIFICITY_MAX - POOL_SPECIFICITY_MIN;
    let numerator = (total_rows - document_frequency) as i64 * span;
    let rounded = (numerator + (total_rows as i64 / 2)) / total_rows as i64;
    (POOL_SPECIFICITY_MIN + rounded).clamp(POOL_SPECIFICITY_MIN, POOL_SPECIFICITY_MAX)
}

/// Immutable request-scoped rank inputs: one query shape, content term
/// groups, query capability-domain ordering, bounded row-domain
/// projections keyed by row identity, and bounded pool-derived term
/// specificity weights. Built once per request from the prepared candidate
/// rows with zero index reads; rank keys are pure reads.
#[derive(Debug, Clone)]
pub struct QueryRankContext {
    shape: QueryShape,
    term_groups: Vec<HashSet<String>>,
    term_weights: Vec<i64>,
    row_domains: HashMap<String, Vec<(String, f32)>>,
    file_counts: HashMap<String, usize>,
    domain_counts: HashMap<String, usize>,
    dominant_file: Option<String>,
    pooled_names: HashSet<String>,
    file_grounded_counts: HashMap<String, usize>,
    file_max_subject_counts: HashMap<String, usize>,
    pool_max_subject: usize,
    rwr_mass: HashMap<super::evidence::RowIdentity, f64>,
    rwr_max: f64,
    rwr_nodes: usize,
    file_leg_counts: HashMap<String, usize>,
    taxonomy: Option<std::sync::Arc<crate::taxonomy::Taxonomy>>,
    query_paths: Vec<crate::taxonomy::SegmentPath>,
    rwr2_mass: HashMap<super::evidence::RowIdentity, f64>,
    rwr2_max: f64,
    rwr2_nodes: usize,
}

impl QueryRankContext {
    /// Build from a raw query and prepared rows. Applies the query-content
    /// projection (generalized focus and action-frame-stripped content terms)
    /// with the same shape derivation as the context-free adapter facade;
    /// pure over the query text and row data, no index or workspace access.
    #[must_use]
    pub fn from_query_and_rows<'a>(
        query: &str,
        rows: impl IntoIterator<Item = &'a EvidenceItem>,
    ) -> Self {
        let content = crate::query::query_content(query);
        let shape = QueryShape::from_content(&content);
        Self::from_shape_and_rows(shape, rows)
    }

    /// Build from a raw query, prepared rows, and id adjacency.
    #[must_use]
    pub fn from_query_and_rows_with_adjacency<'a>(
        query: &str,
        rows: impl IntoIterator<Item = &'a EvidenceItem>,
        adjacency: &HashMap<u32, HashSet<u32>>,
    ) -> Self {
        let content = crate::query::query_content(query);
        let shape = QueryShape::from_content(&content);
        Self::from_shape_and_rows_with_adjacency(shape, rows, adjacency)
    }

    /// Build from an explicit shape and prepared rows.
    #[must_use]
    pub fn from_shape_and_rows<'a>(
        shape: QueryShape,
        rows: impl IntoIterator<Item = &'a EvidenceItem>,
    ) -> Self {
        Self::from_shape_and_rows_with_adjacency(shape, rows, &HashMap::new())
    }

    /// Build from an explicit shape, prepared rows, and true graph
    /// adjacency by symbol id (investigation neighbors). Adjacency only
    /// feeds the id-based walk tier; name-link signals are unchanged.
    #[must_use]
    pub fn from_shape_and_rows_with_adjacency<'a>(
        shape: QueryShape,
        rows: impl IntoIterator<Item = &'a EvidenceItem>,
        adjacency: &HashMap<u32, HashSet<u32>>,
    ) -> Self {
        Self::from_shape_and_rows_full(shape, rows, adjacency, None)
    }

    /// Build from a raw query, prepared rows, adjacency, and an
    /// optional generated taxonomy sidecar for funnel fitting.
    #[must_use]
    pub fn from_query_and_rows_with_taxonomy<'a>(
        query: &str,
        rows: impl IntoIterator<Item = &'a EvidenceItem>,
        adjacency: &HashMap<u32, HashSet<u32>>,
        taxonomy: Option<std::sync::Arc<crate::taxonomy::Taxonomy>>,
    ) -> Self {
        Self::from_query_and_rows_with_taxonomy_and_attribution(
            query, rows, adjacency, taxonomy, false,
        )
    }

    /// Build with an explicit stored-test-attribution gate.
    #[must_use]
    pub fn from_query_and_rows_with_taxonomy_and_attribution<'a>(
        query: &str,
        rows: impl IntoIterator<Item = &'a EvidenceItem>,
        adjacency: &HashMap<u32, HashSet<u32>>,
        taxonomy: Option<std::sync::Arc<crate::taxonomy::Taxonomy>>,
        is_test_attribution: bool,
    ) -> Self {
        let content = crate::query::query_content(query);
        let shape =
            QueryShape::from_content(&content).with_is_test_attribution(is_test_attribution);
        Self::from_shape_and_rows_full(shape, rows, adjacency, taxonomy)
    }

    #[must_use]
    pub fn from_shape_and_rows_full<'a>(
        shape: QueryShape,
        rows: impl IntoIterator<Item = &'a EvidenceItem>,
        adjacency: &HashMap<u32, HashSet<u32>>,
        taxonomy: Option<std::sync::Arc<crate::taxonomy::Taxonomy>>,
    ) -> Self {
        let term_groups = query_term_groups(&shape.terms);
        let table = crate::query::capability_table();
        let mut row_domains = HashMap::new();
        let mut file_counts: HashMap<String, usize> = HashMap::new();
        let mut domain_counts: HashMap<String, usize> = HashMap::new();
        let mut seen_rows = HashSet::new();
        let mut pooled_names = HashSet::new();
        let mut file_grounded_counts: HashMap<String, usize> = HashMap::new();
        let mut descriptors: Vec<(super::evidence::RowIdentity, Vec<String>, usize, u32)> =
            Vec::new();
        let mut file_leg_counts: HashMap<String, usize> = HashMap::new();
        let mut document_frequencies = vec![0usize; term_groups.len()];
        for item in rows {
            let key = super::adapter::source::canonical_evidence_id(&item.file, item.symbol_id);
            row_domains.entry(key.clone()).or_insert_with(|| {
                crate::query::classify_row_domains(table, &item.symbol, &item.file, &item.doc)
            });
            if !seen_rows.insert(row_identity_key(item)) {
                continue;
            }
            pooled_names.insert(item.symbol.to_lowercase());
            *file_counts.entry(item.file.clone()).or_insert(0) += 1;
            let (atoms, _) = coverage_with_groups(&term_groups, None, &grounded_hit(item));
            if atoms > 0 {
                *file_grounded_counts.entry(item.file.clone()).or_insert(0) += 1;
            }
            let subject_matches = subject_witnesses(item, &shape.subject_terms).matches;
            let mut links: Vec<String> = item
                .callers
                .iter()
                .chain(item.callees.iter())
                .map(|name| name.to_lowercase())
                .collect();
            links.extend(item.usage.iter().map(|site| site.symbol.to_lowercase()));
            descriptors.push((
                row_identity_key(item),
                links,
                subject_matches,
                item.symbol_id,
            ));
            if item.recall_rungs.len() >= 2 {
                *file_leg_counts.entry(item.file.clone()).or_insert(0) += 1;
            }
            if let Some((domain, _)) = row_domains.get(&key).and_then(|scores| scores.first())
                && domain != "general"
            {
                *domain_counts.entry(domain.clone()).or_insert(0) += 1;
            }
            let row_tokens =
                text_token_forms(&format!("{} {} {}", item.symbol, item.signature, item.doc));
            for (index, group) in term_groups.iter().enumerate() {
                if group.iter().any(|form| row_tokens.contains(form)) {
                    document_frequencies[index] += 1;
                }
            }
        }
        let total_rows = seen_rows.len();
        let all_shared = total_rows > 1
            && document_frequencies
                .iter()
                .all(|frequency| *frequency == total_rows);
        let term_weights: Vec<i64> = if total_rows == 0 || all_shared {
            vec![POOL_SPECIFICITY_NEUTRAL; term_groups.len()]
        } else {
            document_frequencies
                .iter()
                .map(|frequency| specificity_weight(*frequency, total_rows))
                .collect()
        };
        let dominant_file = {
            let mut counts: Vec<(&String, usize)> = file_counts
                .iter()
                .map(|(file, count)| (file, *count))
                .collect();
            counts.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
            match counts.as_slice() {
                [(top_file, top_count), (_, second), ..]
                    if *top_count >= crate::explain::policy::DOMINANT_FILE_MULTIPLIER * second
                        && *top_count >= 2 =>
                {
                    Some((*top_file).clone())
                }
                _ => None,
            }
        };
        let pool_max_subject = descriptors
            .iter()
            .map(|(_, _, matches, _)| *matches)
            .max()
            .unwrap_or(0);
        let mut file_max_subject_counts: HashMap<String, usize> = HashMap::new();
        if pool_max_subject > 0 {
            for (identity, _, matches, _) in &descriptors {
                if *matches == pool_max_subject {
                    *file_max_subject_counts
                        .entry(identity.file.clone())
                        .or_insert(0) += 1;
                }
            }
        }
        let (rwr_mass, rwr_max) = random_walk_restart_tiers(&descriptors, &pooled_names);
        let (rwr2_mass, rwr2_max) = random_walk_restart_ids(&descriptors, adjacency);
        let query_paths: Vec<crate::taxonomy::SegmentPath> = match &taxonomy {
            Some(taxonomy) => {
                let mut paths = Vec::new();
                let mut seen_segments: HashSet<String> = HashSet::new();
                for term in shape.terms.iter().chain(shape.subject_terms.iter()) {
                    for segment in crate::query::split_identifier_segments(term) {
                        if segment.chars().count() >= 3
                            && seen_segments.insert(segment.clone())
                            && let Some(path) = taxonomy.segments.get(&segment)
                        {
                            paths.push(path.clone());
                        }
                    }
                }
                paths
            }
            None => Vec::new(),
        };
        Self {
            shape,
            term_groups,
            term_weights,
            row_domains,
            file_counts,
            file_grounded_counts,
            file_max_subject_counts,
            pool_max_subject,
            domain_counts,
            dominant_file,
            pooled_names,
            rwr_mass,
            rwr_max,
            rwr_nodes: descriptors.len(),
            file_leg_counts,
            taxonomy,
            query_paths,
            rwr2_mass,
            rwr2_max,
            rwr2_nodes: descriptors.len(),
        }
    }

    /// The request's query shape.
    #[must_use]
    pub fn shape(&self) -> &QueryShape {
        &self.shape
    }

    /// Query capability domains, most specific first.
    #[must_use]
    pub fn domains(&self) -> &[String] {
        &self.shape.domains
    }

    /// Content term groups owned by this request.
    #[must_use]
    pub fn term_groups(&self) -> &[HashSet<String>] {
        &self.term_groups
    }

    /// Bounded pool-derived specificity weights aligned to `term_groups`.
    #[must_use]
    pub fn term_weights(&self) -> &[i64] {
        &self.term_weights
    }

    fn lookup_row_domains(&self, item: &EvidenceItem) -> Option<&[(String, f32)]> {
        let key = super::adapter::source::canonical_evidence_id(&item.file, item.symbol_id);
        self.row_domains.get(&key).map(Vec::as_slice)
    }

    /// Bounded row-domain scores for a prepared row (computed once at
    /// context construction); rows arriving after retrieval fall back to the
    /// same centralized projection.
    #[must_use]
    pub fn row_domain_scores(&self, item: &EvidenceItem) -> Vec<(String, f32)> {
        match self.lookup_row_domains(item) {
            Some(scores) => scores.to_vec(),
            None => crate::query::classify_row_domains(
                crate::query::capability_table(),
                &item.symbol,
                &item.file,
                &item.doc,
            ),
        }
    }

    /// Candidate late pool-concentration fit for one row from this
    /// request context. Pure read: counts were computed once from the
    /// deduplicated prepared pool; rows arriving later fall back to neutral
    /// or the centralized row-domain projection.
    #[must_use]
    pub fn pool_concentration_fit(&self, item: &EvidenceItem) -> u8 {
        let file_count = self.file_counts.get(&item.file).copied().unwrap_or(1);
        let domain_count = match self
            .lookup_row_domains(item)
            .and_then(|scores| scores.first())
        {
            Some((domain, _)) if domain != "general" => {
                self.domain_counts.get(domain).copied().unwrap_or(1)
            }
            Some(_) => 1,
            None => {
                let scores = crate::query::classify_row_domains(
                    crate::query::capability_table(),
                    &item.symbol,
                    &item.file,
                    &item.doc,
                );
                match scores.first() {
                    Some((domain, _)) if domain != "general" => {
                        self.domain_counts.get(domain).copied().unwrap_or(1)
                    }
                    _ => 1,
                }
            }
        };
        pool_concentration_fit_values(file_count, domain_count)
    }

    /// Pure task-value features for one row from this request context.
    #[must_use]
    pub fn features(&self, item: &EvidenceItem) -> TaskValueFeatures {
        let mut features = task_value_features_parts(
            item,
            &self.shape,
            &self.term_groups,
            Some(&self.term_weights),
            self.lookup_row_domains(item),
        );
        features.pool_concentration_fit = self.pool_concentration_fit(item);
        features.dominant_file_fit = self.dominant_file_fit(item);
        features.cluster_fit = self.cluster_fit(item);
        features
    }

    /// Cluster-concentration fit for one row from this request context:
    /// file mates (other pooled rows in the same file) and graph links
    /// (distinct pooled symbol names in the row's caller/callee/usage
    /// names) combine into a 0..=[`CLUSTER_FIT_MAX`] tier. Uniform pools
    /// score flat, so the signal cannot fire without concentration.
    #[must_use]
    pub fn cluster_fit(&self, item: &EvidenceItem) -> u8 {
        let file_mates = self
            .file_counts
            .get(&item.file)
            .copied()
            .unwrap_or(1)
            .saturating_sub(1);
        cluster_tier(self.cluster_edge_links(item), file_mates)
    }

    /// Distinct pooled symbol names this row links to by name.
    fn cluster_edge_links(&self, item: &EvidenceItem) -> usize {
        let own_name = item.symbol.to_lowercase();
        let mut linked: HashSet<String> = HashSet::new();
        for name in item.callers.iter().chain(item.callees.iter()) {
            let lower = name.to_lowercase();
            if lower != own_name && self.pooled_names.contains(&lower) {
                linked.insert(lower);
            }
        }
        for site in &item.usage {
            let lower = site.symbol.to_lowercase();
            if lower != own_name && self.pooled_names.contains(&lower) {
                linked.insert(lower);
            }
        }
        linked.len()
    }

    /// Grounded cluster fit: file mates count only when the mate row
    /// itself matches query term groups (grounded atoms > 0), mirroring
    /// distinct-matched-symbol co-location rather than raw pool density.
    #[must_use]
    pub fn cluster_fit_grounded(&self, item: &EvidenceItem) -> u8 {
        let (own_atoms, _) = coverage_with_groups(&self.term_groups, None, &grounded_hit(item));
        let grounded_in_file = self
            .file_grounded_counts
            .get(&item.file)
            .copied()
            .unwrap_or(0)
            .saturating_sub(usize::from(own_atoms > 0));
        cluster_tier(self.cluster_edge_links(item), grounded_in_file)
    }

    /// Guarded cluster fit: the plain fit, withheld entirely from rows
    /// with no query grounding (no grounded atoms and no subject match),
    /// so isolated-but-relevant rows are not demoted below clustered
    /// noise.
    #[must_use]
    pub fn cluster_fit_guarded(&self, item: &EvidenceItem) -> u8 {
        let (atoms, _) = coverage_with_groups(&self.term_groups, None, &grounded_hit(item));
        if atoms == 0 && subject_witnesses(item, &self.shape.subject_terms).matches == 0 {
            return 0;
        }
        self.cluster_fit(item)
    }

    /// Subject cluster fit: plain tiers computed over file mates that
    /// themselves match structured subject terms, withheld entirely
    /// when the row itself has no subject match. This separates
    /// "the answer's home file" (subject-matching mates) from "a big
    /// file that merely contributed many pool rows".
    #[must_use]
    pub fn cluster_fit_subject(&self, item: &EvidenceItem) -> u8 {
        let own_matches = subject_witnesses(item, &self.shape.subject_terms).matches;
        if own_matches == 0 || own_matches < self.pool_max_subject {
            return 0;
        }
        let subject_mates = self
            .file_max_subject_counts
            .get(&item.file)
            .copied()
            .unwrap_or(0)
            .saturating_sub(1);
        cluster_tier(self.cluster_edge_links(item), subject_mates)
    }

    /// Random-walk concentration tier for one row: mass from a
    /// restart-walk (alpha 0.25 toward uniform restart, 25 iterations)
    /// over the pooled name-link graph, tiered against the pool max.
    #[must_use]
    pub fn cluster_rwr_fit(&self, item: &EvidenceItem) -> u8 {
        if self.rwr_nodes <= 1 || self.rwr_max <= 0.0 {
            return 0;
        }
        let mass = self
            .rwr_mass
            .get(&row_identity_key(item))
            .copied()
            .unwrap_or(1.0 / self.rwr_nodes as f64);
        let uniform = 1.0 / self.rwr_nodes as f64;
        if mass >= 0.5 * self.rwr_max {
            CLUSTER_FIT_MAX
        } else if mass >= 0.25 * self.rwr_max {
            CLUSTER_FIT_MAX - 1
        } else if mass > uniform {
            1
        } else {
            0
        }
    }

    /// Leg-agreement fit: rows in files where multiple recall legs
    /// landed at least two rows (each row itself multi-leg) earn the
    /// top tier; a multi-leg row with one multi-leg mate earns the
    /// middle; any multi-leg mate earns the low tier.
    #[must_use]
    pub fn leg_agreement_fit(&self, item: &EvidenceItem) -> u8 {
        let self_multi = item.recall_rungs.len() >= 2;
        let mates = self
            .file_leg_counts
            .get(&item.file)
            .copied()
            .unwrap_or(0)
            .saturating_sub(usize::from(self_multi));
        if mates >= 2 || (self_multi && mates >= 1) {
            2
        } else if mates >= 1 {
            1
        } else {
            0
        }
    }

    /// Id-adjacency walk tier for one row (true graph edges among
    /// pooled rows, tiered against the pool maximum like the name-link
    /// walk).
    #[must_use]
    pub fn cluster_rwr2_fit(&self, item: &EvidenceItem) -> u8 {
        if self.rwr2_nodes <= 1 || self.rwr2_max <= 0.0 {
            return 0;
        }
        let mass = self
            .rwr2_mass
            .get(&row_identity_key(item))
            .copied()
            .unwrap_or(1.0 / self.rwr2_nodes as f64);
        let uniform = 1.0 / self.rwr2_nodes as f64;
        if mass >= 0.5 * self.rwr2_max {
            CLUSTER_FIT_MAX
        } else if mass >= 0.25 * self.rwr2_max {
            CLUSTER_FIT_MAX - 1
        } else if mass > uniform {
            1
        } else {
            0
        }
    }

    /// Taxonomy funnel fit for one row: shared funnel depth (leaf 2,
    /// root/cross-reference 1) between the row symbol's segment paths
    /// and the query segment paths; 0 without a taxonomy sidecar.
    #[must_use]
    pub fn funnel_fit(&self, item: &EvidenceItem) -> u8 {
        match &self.taxonomy {
            Some(taxonomy) => {
                let segments = crate::query::split_identifier_segments(&item.symbol);
                taxonomy.funnel_fit(&self.query_paths, &segments)
            }
            None => 0,
        }
    }

    /// Dominant-file fit for one row from this request context: highest
    /// when the row's file dominates the pool (or no file dominates),
    /// one less otherwise.
    #[must_use]
    pub fn dominant_file_fit(&self, item: &EvidenceItem) -> u8 {
        match &self.dominant_file {
            Some(file) if *file != item.file => DOMINANT_FILE_FIT_MAX - 1,
            _ => DOMINANT_FILE_FIT_MAX,
        }
    }

    /// Pure task-value key for one row from this request context.
    #[must_use]
    pub fn task_value_key(&self, item: &EvidenceItem) -> TaskValueKey {
        TaskValueKey::from_features(self.features(item))
    }

    /// Conceptual-demotion fit for one row under this request's shape.
    #[must_use]
    pub fn conceptual_demotion_fit(&self, item: &EvidenceItem) -> u8 {
        conceptual_demotion_fit(item, &self.shape)
    }
}

/// Shared grounded-hit view of one row for the existing query matchers.
#[must_use]
pub fn grounded_hit(item: &EvidenceItem) -> GroundedHit {
    GroundedHit {
        id: item.symbol_id.to_string(),
        name: item.symbol.clone(),
        content: item.signature.clone(),
        doc: item.doc.clone(),
        vector_score: None,
        edge_names: [item.callers.clone(), item.callees.clone()].concat(),
    }
}

/// Count distinct query term groups grounded as whole words by a row.
///
/// `terms` carries each base query term with its stem aliases. Counting the
/// raw term list separately lets one word (`settings`) inflate coverage as
/// three atoms (`settings`, `sett`, `setting`). Group forms that overlap by
/// stem and count each group at most once; row tokens keep their own stem
/// forms so inflected code names still match. Rank-local: shared coverage
/// and the gate stay unchanged.
fn eligible_weighted_group(group: &HashSet<String>) -> bool {
    if group.iter().any(|form| is_generic_structural_term(form)) {
        return false;
    }
    !group
        .iter()
        .all(|form| form.is_ascii() && form.chars().count() < 4)
}

fn coverage_with_groups(
    groups: &[HashSet<String>],
    weights: Option<&[i64]>,
    hit: &GroundedHit,
) -> (usize, i64) {
    let haystack = format!("{} {} {}", hit.name, hit.content, hit.doc);
    let tokens = text_token_forms(&haystack);
    let mut count = 0usize;
    let mut weighted = 0i64;
    for (index, group) in groups.iter().enumerate() {
        if group.iter().any(|form| tokens.contains(form)) {
            count += 1;
            if eligible_weighted_group(group) {
                weighted += weights
                    .and_then(|values| values.get(index).copied())
                    .unwrap_or(POOL_SPECIFICITY_NEUTRAL);
            }
        }
    }
    (count, weighted)
}

/// Whole-word matching for structured subject witnesses: the query term
/// matches a whole row token or a stem of one, never a substring. Query-side
/// stems are not expanded here, so `changing` does not match `changed` while
/// `files` still matches the stemmed token `file`.
fn row_names_subject_whole(terms: &[String], hit: &GroundedHit) -> bool {
    if terms.is_empty() {
        return true;
    }
    let haystack = format!("{} {} {}", hit.name, hit.edge_names.join(" "), hit.doc);
    let tokens = text_token_forms(&haystack);
    terms.iter().any(|term| whole_token_match(term, &tokens))
}

#[derive(Debug, Clone, Copy, Default)]
struct SubjectWitnesses {
    matches: usize,
    name: usize,
    edge: usize,
    signature_doc: usize,
    tier: u8,
}

/// Count non-generic subject terms matching one already-expanded token set.
fn matching_subject_count(terms: &[&String], tokens: &HashSet<String>) -> usize {
    terms
        .iter()
        .filter(|term| whole_token_match(term, tokens))
        .count()
}

/// Explicit tiered structural subject witnesses over existing row data.
/// `matches` preserves the legacy unique-term count over name, caller/callee,
/// and doc evidence for the default key; the separate tiers are pure
/// candidate features: symbol name (highest), edge/usage, signature/doc
/// (lowest). All share the same whole-word/stem matcher and generic filter.
fn subject_witnesses(item: &EvidenceItem, subject_terms: &[String]) -> SubjectWitnesses {
    if subject_terms.is_empty() {
        return SubjectWitnesses::default();
    }
    let legacy_terms: Vec<&String> = subject_terms
        .iter()
        .filter(|term| !is_generic_subject_term(term))
        .collect();
    let terms: Vec<&String> = subject_terms
        .iter()
        .filter(|term| !is_generic_structural_term(term))
        .collect();
    if legacy_terms.is_empty() && terms.is_empty() {
        return SubjectWitnesses::default();
    }
    let name_tokens = text_token_forms(&item.symbol);
    let legacy_edge_tokens = text_token_forms(&format!(
        "{} {}",
        item.callers.join(" "),
        item.callees.join(" ")
    ));
    let usage_symbols: Vec<&str> = item.usage.iter().map(|site| site.symbol.as_str()).collect();
    let edge_tokens = text_token_forms(&format!(
        "{} {} {}",
        item.callers.join(" "),
        item.callees.join(" "),
        usage_symbols.join(" ")
    ));
    let legacy_doc_tokens = text_token_forms(&item.doc);
    let signature_doc_tokens = text_token_forms(&format!("{} {}", item.signature, item.doc));
    let matches = legacy_terms
        .iter()
        .filter(|term| {
            whole_token_match(term, &name_tokens)
                || whole_token_match(term, &legacy_edge_tokens)
                || whole_token_match(term, &legacy_doc_tokens)
        })
        .count();
    let name = matching_subject_count(&terms, &name_tokens);
    let edge = matching_subject_count(&terms, &edge_tokens);
    let signature_doc = matching_subject_count(&terms, &signature_doc_tokens);
    let tier = if name > 0 {
        3
    } else if edge > 0 {
        2
    } else if signature_doc > 0 {
        1
    } else {
        0
    };
    SubjectWitnesses {
        matches,
        name,
        edge,
        signature_doc,
        tier,
    }
}

/// Edge/name/path structural witness over existing row data only.
fn edge_witness(item: &EvidenceItem, shape: &QueryShape) -> u8 {
    let mut edge_names = [item.callers.clone(), item.callees.clone()].concat();
    edge_names.extend(item.usage.iter().map(|site| site.symbol.clone()));
    if edge_names.is_empty() {
        return 0;
    }
    let edge_hit = GroundedHit {
        id: item.symbol_id.to_string(),
        name: String::new(),
        content: String::new(),
        doc: String::new(),
        vector_score: None,
        edge_names,
    };
    let query_match = !shape.terms.is_empty() && row_names_subject_whole(&shape.terms, &edge_hit);
    let subject_match =
        !shape.subject_terms.is_empty() && row_names_subject_whole(&shape.subject_terms, &edge_hit);
    u8::from(query_match || subject_match)
}

/// Path witness: the row's file path names a structured subject term as an
/// exact whole path token (camel/snake aware), and the row's own symbol name
/// names the same term. A path alone would promote every member of a matching
/// directory (for example every `Ready`/`Wait` constant in a vectors file).
fn path_witness(item: &EvidenceItem, subject_terms: &[String]) -> u8 {
    if subject_terms.is_empty() {
        return 0;
    }
    let path_tokens: std::collections::HashSet<String> =
        tokens_with_camel_subtokens(&item.file.to_lowercase())
            .into_iter()
            .collect();
    let name_tokens: std::collections::HashSet<String> =
        tokens_with_camel_subtokens(&item.symbol.to_lowercase())
            .into_iter()
            .collect();
    u8::from(
        subject_terms.iter().any(|term| {
            whole_token_match(term, &path_tokens) && whole_token_match(term, &name_tokens)
        }),
    )
}

/// Domain witness: grade how strongly the row's own capability-domain
/// evidence supports the query's domains.
///
/// A row can belong to more than one capability domain (module ownership plus
/// name/doc evidence). The primary query domain is bucketed by attachment
/// strength: strong (module/name/broad support) 3, ordinary 2, a passing
/// mention 1. Secondary query domains stay capped at 1 so a generic supporting
/// domain can never route the answer over the primary one. General domains
/// never witness.
fn domain_witness_from_scores(
    item: &EvidenceItem,
    shape: &QueryShape,
    row_domains: &[(String, f32)],
) -> u8 {
    if shape.domains.is_empty() {
        return 0;
    }
    let mut best = 0u8;
    for (position, query_domain) in shape.domains.iter().take(3).enumerate() {
        if query_domain == "general" || query_domain.is_empty() {
            continue;
        }
        let score = row_domains
            .iter()
            .find(|(domain, _)| domain == query_domain)
            .map(|(_, score)| *score)
            .unwrap_or_else(|| {
                if item.domain.as_deref() == Some(query_domain.as_str()) {
                    2.0
                } else {
                    0.0
                }
            });
        if score <= 0.0 {
            continue;
        }
        let tier = if position == 0 {
            if score >= 3.0 {
                3
            } else if score >= 1.0 {
                2
            } else {
                1
            }
        } else if score >= 1.0 {
            1
        } else {
            0
        };
        best = best.max(tier);
    }
    best
}

/// Minimum term length for a path/ownership witness candidate: short tokens
/// never qualify. Provisional task-value constant pending calibration.
const DOMAIN_PATH_MIN_TERM_CHARS: usize = 4;

/// Whole-word path-token match with a safe morphology bridge. Both sides
/// use the shared form derivation; distinct -ing/-ed inflections are kept
/// apart so `changing` never matches `changed`.
fn path_term_matches(term: &str, file_name: &str) -> bool {
    let tokens = text_token_forms(file_name);
    let forms = crate::query::term_forms(term);
    if !forms.iter().any(|form| tokens.contains(form)) {
        return false;
    }
    let lower = term.to_lowercase();
    !tokens_with_camel_subtokens(file_name).iter().any(|token| {
        (lower.ends_with("ing") && token.ends_with("ed"))
            || (lower.ends_with("ed") && token.ends_with("ing"))
    })
}

/// Candidate domain-guarded path/ownership witness: a file-basename token
/// matches a non-generic query content term through the shared forms, and
/// the row's capability domain matches the primary query domain. Only the
/// file's own name is used, so a matching directory never promotes every
/// member. The existing symbol-name path witness remains the stronger
/// tier; this candidate stays out of the default key until calibrated.
fn domain_guarded_path_witness(
    item: &EvidenceItem,
    shape: &QueryShape,
    row_domains: &[(String, f32)],
) -> u8 {
    let Some(primary) = shape.domains.first() else {
        return 0;
    };
    if primary.is_empty() || primary == "general" {
        return 0;
    }
    let domain_attached = row_domains
        .iter()
        .any(|(domain, score)| domain == primary && *score > 0.0)
        || item.domain.as_deref() == Some(primary.as_str());
    if !domain_attached {
        return 0;
    }
    let file_name = item.file.rsplit('/').next().unwrap_or(&item.file);
    let matched = shape.content_terms.iter().any(|term| {
        !is_generic_structural_term(term)
            && term.chars().count() >= DOMAIN_PATH_MIN_TERM_CHARS
            && path_term_matches(term, file_name)
    });
    u8::from(matched)
}

/// Pure row target-nature projection over existing kind/location/name-shape
/// metadata, reusing the analyst `TargetNature` vocabulary (no parallel
/// enum). Test/fixture locations and test-named symbols map to `Test`;
/// production kinds map to `Module`, `Callable`, or `Type`; remaining rows
/// use location/name-shape only for configuration/error hints.
#[must_use]
pub fn target_nature_of(item: &EvidenceItem) -> TargetNature {
    target_nature_of_with_attribution(item, false)
}

/// Target nature with explicit stored test attribution gating.
#[must_use]
pub fn target_nature_of_with_attribution(
    item: &EvidenceItem,
    is_test_attribution: bool,
) -> TargetNature {
    let attribution = crate::query::test_attribution(
        &item.file,
        &item.symbol,
        is_test_attribution.then_some(item.is_test).flatten(),
    );
    if attribution.is_test_or_fixture() {
        return TargetNature::Test;
    }
    let lower_name = item.symbol.to_lowercase();
    match item.kind.as_str() {
        "Module" => TargetNature::Module,
        "Function" | "Method" | "Macro" => TargetNature::Callable,
        "Struct" | "Enum" | "Trait" | "Interface" | "Class" | "TypeAlias" => TargetNature::Type,
        _ => {
            let lower_file = item.file.to_lowercase();
            let name_tokens = tokens_with_camel_subtokens(&lower_name);
            let config_path = lower_file
                .split(['/', '.'])
                .any(|segment| matches!(segment, "config" | "settings" | "configuration"));
            if config_path
                || name_tokens.iter().any(|token| {
                    matches!(
                        token.as_str(),
                        "config" | "configuration" | "settings" | "setting"
                    )
                })
            {
                TargetNature::Configuration
            } else if name_tokens
                .iter()
                .any(|token| matches!(token.as_str(), "error" | "errors"))
            {
                TargetNature::Error
            } else {
                TargetNature::Unknown
            }
        }
    }
}

/// Named definition kind requested by a query's content terms, using the
/// same `TargetNature` vocabulary.
fn named_target_nature(shape: &QueryShape) -> Option<TargetNature> {
    for term in &shape.content_terms {
        let lower = term.to_lowercase();
        let nature = match lower.as_str() {
            "function" | "functions" | "method" | "methods" | "callable" | "callables" => {
                Some(TargetNature::Callable)
            }
            "struct" | "structs" | "enum" | "enums" | "trait" | "traits" | "interface"
            | "interfaces" | "class" | "classes" | "type" | "types" => Some(TargetNature::Type),
            "module" | "modules" => Some(TargetNature::Module),
            "config" | "configuration" | "settings" | "setting" => {
                Some(TargetNature::Configuration)
            }
            "workflow" | "workflows" | "pipeline" | "pipelines" => Some(TargetNature::Workflow),
            "test" | "tests" => Some(TargetNature::Test),
            "documentation" | "document" | "documents" | "docs" | "readme" => {
                Some(TargetNature::Documentation)
            }
            "architecture" => Some(TargetNature::Architecture),
            "error" | "errors" => Some(TargetNature::Error),
            _ => None,
        };
        if nature.is_some() {
            return nature;
        }
    }
    None
}

/// True for conventional module-owner filenames (language-agnostic set),
/// used only by the pure locate/definition ownership fit.
fn is_module_owner_file(file: &str) -> bool {
    let name = file.rsplit('/').next().unwrap_or(file).to_lowercase();
    matches!(
        name.as_str(),
        "mod.rs"
            | "lib.rs"
            | "main.rs"
            | "__init__.py"
            | "index.ts"
            | "index.tsx"
            | "index.js"
            | "index.jsx"
    )
}

/// Pure target-nature fit stage over existing `Operation`/`Intent`, kind,
/// location, and name-shape metadata. Documented mapping:
/// - `Define` aligns with a named definition kind when the query names one,
///   otherwise prefers canonical definition kinds;
/// - `Explain`/`ListCallers` prefer behavior definitions (`Callable`);
/// - `Locate` (and definition-intent locate-style queries) prefer module /
///   definition owners and canonical definitions;
/// - `Lookup`/`Tour`/`Unknown` keep legacy definition-kind preference.
///
/// Candidate ranking input only; excluded from the default key until
/// calibrated. No producer confidence or judge label enters.
#[must_use]
pub fn target_nature_fit(item: &EvidenceItem, shape: &QueryShape) -> u8 {
    let nature = target_nature_of_with_attribution(item, shape.is_test_attribution);
    let definition = is_definition_kind(&item.kind);
    let canonical = definition
        && crate::query::path_penalty_with_attribution(
            &item.file,
            &item.symbol,
            item.is_test,
            shape.is_test_attribution,
        ) == 0;
    if shape.operation == Operation::Define {
        if let Some(wanted) = named_target_nature(shape) {
            return if nature == wanted {
                3
            } else if definition {
                1
            } else {
                0
            };
        }
        return if canonical {
            3
        } else if definition {
            2
        } else {
            0
        };
    }
    if matches!(shape.operation, Operation::Explain | Operation::ListCallers) {
        return match nature {
            TargetNature::Callable => {
                if canonical {
                    3
                } else {
                    2
                }
            }
            TargetNature::Type
            | TargetNature::Module
            | TargetNature::Configuration
            | TargetNature::Workflow
            | TargetNature::Error => {
                if definition {
                    2
                } else {
                    1
                }
            }
            TargetNature::Test | TargetNature::Documentation | TargetNature::Architecture => {
                if definition {
                    1
                } else {
                    0
                }
            }
            TargetNature::Unknown => 0,
        };
    }
    if shape.operation == Operation::Locate
        || (shape.intent == Intent::Definition && shape.operation != Operation::Define)
    {
        let production = crate::query::path_penalty_with_attribution(
            &item.file,
            &item.symbol,
            item.is_test,
            shape.is_test_attribution,
        ) == 0;
        if nature == TargetNature::Module || (is_module_owner_file(&item.file) && production) {
            return 3;
        }
        return if canonical {
            2
        } else if definition {
            1
        } else {
            0
        };
    }
    if canonical {
        2
    } else if definition {
        1
    } else {
        0
    }
}

/// Operation-aware symbol kind tier (legacy compatibility field).
fn operation_fit(item: &EvidenceItem, shape: &QueryShape) -> u8 {
    let kind = item.kind.as_str();
    let behavior_kind = matches!(kind, "Function" | "Method");
    match shape.operation {
        Operation::Define => u8::from(is_definition_kind(kind)),
        Operation::Explain => {
            if behavior_kind {
                2
            } else {
                u8::from(is_definition_kind(kind))
            }
        }
        Operation::ListCallers => {
            if behavior_kind {
                2
            } else {
                u8::from(is_definition_kind(kind))
            }
        }
        Operation::Locate => {
            if kind == "Module" {
                2
            } else if behavior_kind {
                1
            } else {
                u8::from(is_definition_kind(kind))
            }
        }
        Operation::Lookup | Operation::Tour | Operation::Unknown => {
            u8::from(is_definition_kind(kind))
        }
    }
}

fn task_value_features_parts(
    item: &EvidenceItem,
    shape: &QueryShape,
    term_groups: &[HashSet<String>],
    term_weights: Option<&[i64]>,
    row_domains: Option<&[(String, f32)]>,
) -> TaskValueFeatures {
    let hit = grounded_hit(item);
    let path_penalty = crate::query::path_penalty_with_attribution(
        &item.file,
        &item.symbol,
        item.is_test,
        shape.is_test_attribution,
    );
    let production = match path_penalty {
        0 => 2,
        1 => 1,
        _ => 0,
    };
    let computed_domains;
    let row_domains = match row_domains {
        Some(scores) => scores,
        None => {
            computed_domains = if shape.domains.is_empty() {
                Vec::new()
            } else {
                crate::query::classify_row_domains(
                    crate::query::capability_table(),
                    &item.symbol,
                    &item.file,
                    &item.doc,
                )
            };
            &computed_domains
        }
    };
    let domain_witness = domain_witness_from_scores(item, shape, row_domains);
    let domain_guarded_path = domain_guarded_path_witness(item, shape, row_domains);
    let subjects = subject_witnesses(item, &shape.subject_terms);
    let (grounded_atoms, weighted_coverage) = coverage_with_groups(term_groups, term_weights, &hit);
    TaskValueFeatures {
        contentful: u8::from(!item.signature.is_empty() || !item.doc.is_empty()),
        implements_arrival: u8::from(item.implements_arrival),
        subject_matches: subjects.matches,
        path_witness: path_witness(item, &shape.subject_terms),
        domain_witness,
        grounded_atoms,
        edge_witness: edge_witness(item, shape),
        operation_fit: operation_fit(item, shape),
        production,
        subject_tier: subjects.tier,
        name_subject_matches: subjects.name,
        edge_subject_matches: subjects.edge,
        signature_doc_subject_matches: subjects.signature_doc,
        domain_guarded_path_witness: domain_guarded_path,
        weighted_coverage,
        target_nature_fit: target_nature_fit(item, shape),
        pool_concentration_fit: POOL_CONCENTRATION_MAX,
        conceptual_demotion_fit: conceptual_demotion_fit(item, shape),
        dominant_file_fit: DOMINANT_FILE_FIT_MAX,
        cluster_fit: 0,
    }
}

/// Maximum conceptual-demotion fit (no demotion). Test-named rows score 0,
/// fixture/generated paths and field/parameter rows score 1.
pub const CONCEPTUAL_DEMOTION_MAX_FIT: u8 = 2;

/// Pure demotion fit for conceptual targets over existing row metadata
/// (`path_penalty`/`is_fixture_path` plus the row kind). Non-conceptual
/// intents and explicit test/field/parameter questions never demote.
/// Candidate feature only: excluded from the ordered task-value key, and
/// no producer label or confidence enters.
#[must_use]
pub fn conceptual_demotion_fit(item: &EvidenceItem, shape: &QueryShape) -> u8 {
    if shape.intent != Intent::Conceptual {
        return CONCEPTUAL_DEMOTION_MAX_FIT;
    }
    let explicit = shape.content_terms.iter().any(|term| {
        matches!(
            term.to_lowercase().as_str(),
            "test" | "tests" | "field" | "fields" | "parameter" | "parameters"
        )
    });
    if explicit {
        return CONCEPTUAL_DEMOTION_MAX_FIT;
    }
    let penalty = crate::query::path_penalty_with_attribution(
        &item.file,
        &item.symbol,
        item.is_test,
        shape.is_test_attribution,
    );
    if penalty >= 2 {
        return 0;
    }
    let fixture_like = penalty == 1;
    let field_like = matches!(item.kind.as_str(), "Field" | "Parameter");
    if fixture_like || field_like {
        1
    } else {
        CONCEPTUAL_DEMOTION_MAX_FIT
    }
}

/// Candidate late crowding-guard stage value (higher fit is less crowded);
/// kept out of the default ordered key until calibrated.
#[must_use]
pub fn pool_concentration_stage(features: &TaskValueFeatures) -> i64 {
    i64::from(features.pool_concentration_fit)
}

/// Pure task-value feature projection for one row.
#[must_use]
pub fn task_value_features(item: &EvidenceItem, shape: &QueryShape) -> TaskValueFeatures {
    let term_groups = query_term_groups(&shape.terms);
    task_value_features_parts(item, shape, &term_groups, None, None)
}

/// Pure task-value key for one row.
#[must_use]
pub fn task_value_key(item: &EvidenceItem, shape: &QueryShape) -> TaskValueKey {
    TaskValueKey::from_features(task_value_features(item, shape))
}

/// Advisory judge tier; a producer label kept out of the task-value key.
#[must_use]
pub fn judge_tier(item: &EvidenceItem) -> u8 {
    match item.judge.as_ref().map(|mark| mark.label.as_str()) {
        Some("relevant") => 2,
        Some("partial") => 1,
        _ => 0,
    }
}

/// Build the full staged key: task value first, judge advisory tier last.
#[must_use]
pub fn rank_key(item: &EvidenceItem, shape: &QueryShape) -> RankKey {
    RankKey {
        task: task_value_key(item, shape),
        judge_tier: judge_tier(item),
    }
}
