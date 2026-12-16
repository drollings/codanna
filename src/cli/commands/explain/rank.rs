//! Pure task-value ranking projection for recall pools.
//!
//! Two axes stay separate: task-value features derived from query structure
//! and row/code evidence, and advisory producer labels (`judge_tier`) that
//! never leak into the task-value stage. Ordering is a staged lexicographic
//! key rather than a weighted sum, so each feature's intent is inspectable.

use crate::query::{GroundedHit, Intent, Operation, Subject, classify, interpret_structure, row_names_subject, word_grounded_atoms};

use super::evidence::{EvidenceItem, is_definition_kind, path_penalty};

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
        Self {
            intent: classify(query).intent,
            operation: parsed.operation,
            subject_terms,
            terms: terms.to_vec(),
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
            terms,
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
    /// Whole-word grounded query atoms.
    pub grounded_atoms: usize,
    /// Caller/callee/call-site edge names ground the query or subject.
    pub edge_witness: u8,
    /// Operation/intent-appropriate symbol kind tier.
    pub operation_fit: u8,
    /// Production path outranks fixture/test paths.
    pub production: u8,
}

/// Staged lexicographic task-value key; earlier stages dominate later ones.
/// One fixed feature order serves every caller; producer judge labels stay
/// in the trailing [`RankKey`] tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskValueKey {
    pub contentful: u8,
    pub implements_arrival: u8,
    pub subject_matches: usize,
    pub path_witness: u8,
    pub grounded_atoms: usize,
    pub edge_witness: u8,
    pub operation_fit: u8,
    pub production: u8,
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
            grounded_atoms: features.grounded_atoms,
            edge_witness: features.edge_witness,
            operation_fit: features.operation_fit,
            production: features.production,
        }
    }

    fn cmp_stages(&self, other: &Self) -> std::cmp::Ordering {
        self.contentful
            .cmp(&other.contentful)
            .then_with(|| self.implements_arrival.cmp(&other.implements_arrival))
            .then_with(|| self.grounded_atoms.cmp(&other.grounded_atoms))
            .then_with(|| self.subject_matches.cmp(&other.subject_matches))
            .then_with(|| self.path_witness.cmp(&other.path_witness))
            .then_with(|| self.edge_witness.cmp(&other.edge_witness))
            .then_with(|| self.operation_fit.cmp(&other.operation_fit))
            .then_with(|| self.production.cmp(&other.production))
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

/// Count structured subject terms named by the row using the shared
/// subject-naming helper, one term at a time.
fn subject_matches(item: &EvidenceItem, subject_terms: &[String]) -> usize {
    if subject_terms.is_empty() {
        return 0;
    }
    let hit = grounded_hit(item);
    subject_terms
        .iter()
        .filter(|term| row_names_subject(std::slice::from_ref(*term), &hit))
        .count()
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
    let query_match = !shape.terms.is_empty()
        && row_names_subject(&shape.terms, &edge_hit);
    let subject_match = !shape.subject_terms.is_empty()
        && row_names_subject(&shape.subject_terms, &edge_hit);
    u8::from(query_match || subject_match)
}

/// Path witness: the row's file path names a structured subject term.
fn path_witness(item: &EvidenceItem, subject_terms: &[String]) -> u8 {
    if subject_terms.is_empty() {
        return 0;
    }
    let file = item.file.to_lowercase();
    u8::from(
        subject_terms
            .iter()
            .any(|term| !term.is_empty() && file.contains(term.as_str())),
    )
}

/// Operation-aware symbol kind tier.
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

/// Pure task-value feature projection for one row.
#[must_use]
pub fn task_value_features(
    item: &EvidenceItem,
    shape: &QueryShape,
) -> TaskValueFeatures {
    let hit = grounded_hit(item);
    let path_penalty = path_penalty(&item.file, &item.symbol);
    let production = match path_penalty {
        0 => 2,
        1 => 1,
        _ => 0,
    };
    TaskValueFeatures {
        contentful: u8::from(!item.signature.is_empty() || !item.doc.is_empty()),
        implements_arrival: u8::from(item.implements_arrival),
        subject_matches: subject_matches(item, &shape.subject_terms),
        path_witness: path_witness(item, &shape.subject_terms),
        grounded_atoms: word_grounded_atoms(&shape.terms, &hit),
        edge_witness: edge_witness(item, shape),
        operation_fit: operation_fit(item, shape),
        production,
    }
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

/// Compatibility ranking wrapper over the shared projection: the legacy
/// profile preserves prior feature order for structural/non-recall paths.
#[must_use]
pub fn legacy_rank_key(item: &EvidenceItem, terms: &[String]) -> RankKey {
    rank_key(item, &QueryShape::legacy(terms))
}
