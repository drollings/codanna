//! Deterministic grounding gate with honest abstention, shadow-first.
//!
//! Term floor plus relative vector margin; keep-all until earned.

use super::recall::Rung;
use std::collections::HashSet;

/// One judged row: text to ground plus optional vector evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundedHit {
    /// Stable identity for audit lines.
    pub id: String,
    /// Symbol name; grounding counts camel-subtoken matches here.
    pub name: String,
    /// Code excerpt or signature text.
    pub content: String,
    /// Doc comment text.
    pub doc: String,
    /// Vector cosine when the hit came from the vector rung.
    pub vector_score: Option<f32>,
    /// Caller/callee names when the serving path already fetched them.
    pub edge_names: Vec<String>,
}

/// Per-surface policy: strict surfaces abstain, inspection stays open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatePolicy {
    /// Empty kept set serves everything with reasons instead of nothing.
    pub fail_open: bool,
    /// False measures only; true filters and abstains.
    pub strict: bool,
}

/// Gate outcome with must-not-fire tallies.
#[derive(Debug, Clone, PartialEq)]
pub struct GateDecision {
    /// Input indices kept (shadow: all).
    pub kept: Vec<usize>,
    /// Input indices dropped (shadow: what would drop).
    pub dropped: Vec<usize>,
    /// Strict kept set is empty and the surface refuses silence.
    pub would_abstain: bool,
    /// Checkable refusal reasons when abstaining.
    pub abstain_reasons: Vec<String>,
    /// Grounded atom counts per input hit.
    pub grounded_counts: Vec<usize>,
}

/// Half the terms clamped to [1,3]; zero terms grounds nothing.
#[must_use]
pub fn term_floor(query_terms: &[String]) -> usize {
    if query_terms.is_empty() {
        return 0;
    }
    (query_terms.len() / 2).clamp(1, 3)
}

/// Non-filler query atoms present in name+content+doc, filler-blind.
#[must_use]
pub fn grounded_atoms(query_terms: &[String], hit: &GroundedHit) -> usize {
    let haystack = format!("{} {} {}", hit.name, hit.content, hit.doc).to_lowercase();
    let haystack_tokens: HashSet<String> =
        super::vocabulary::tokens_with_camel_subtokens(&haystack)
            .into_iter()
            .collect();
    query_terms
        .iter()
        .filter(|term| {
            haystack_tokens
                .iter()
                .any(|token| token == *term || token.contains(term.as_str()))
        })
        .count()
}

/// Query atoms that match a whole word of the row, both sides stemmed.
///
/// Stricter than [`grounded_atoms`], which also counts a term buried
/// inside a longer word (`work` inside `workspace`). Ordering and the
/// listing gate read this one: a row that only shares a fragment of a
/// long word is noise, not evidence. Stems on both sides keep `rerank`
/// and `reranking` equivalent without reintroducing substring matches.
#[must_use]
pub fn word_grounded_atoms(query_terms: &[String], hit: &GroundedHit) -> usize {
    let haystack = format!("{} {} {}", hit.name, hit.content, hit.doc).to_lowercase();
    let base: Vec<String> = super::vocabulary::tokens_with_camel_subtokens(&haystack);
    let mut tokens: HashSet<String> = base.iter().cloned().collect();
    for token in &base {
        tokens.extend(super::vocabulary::stem_variants(token));
    }
    query_terms
        .iter()
        .filter(|term| tokens.contains(term.as_str()))
        .count()
}

/// True when one row names the subject in name, edges, or doc.
#[must_use]
pub fn row_names_subject(terms: &[String], hit: &GroundedHit) -> bool {
    if terms.is_empty() {
        return true;
    }
    let haystack = format!(
        "{} {} {}",
        hit.name,
        hit.edge_names.join(" "),
        hit.doc
    )
    .to_lowercase();
    terms.iter().any(|term| haystack.contains(term.as_str()))
}

/// Fraction of kept hits naming the subject in name+edges+doc.
#[must_use]
pub fn subject_coverage(subject: &[String], hits: &[&GroundedHit]) -> f32 {
    if subject.is_empty() || hits.is_empty() {
        return 1.0;
    }
    let named = hits
        .iter()
        .filter(|hit| {
            let haystack = format!(
                "{} {} {}",
                hit.name,
                hit.edge_names.join(" "),
                hit.doc
            )
            .to_lowercase();
            subject.iter().any(|term| haystack.contains(term.as_str()))
        })
        .count();
    named as f32 / hits.len() as f32
}

/// Apply the deterministic gate; shadow measures, strict filters.
#[must_use]
pub fn apply_gate(
    hits: &[GroundedHit],
    query_terms: &[String],
    vector_margin: f32,
    policy: &GatePolicy,
    attempted: &[Rung],
) -> GateDecision {
    let grounded_counts: Vec<usize> =
        hits.iter().map(|hit| grounded_atoms(query_terms, hit)).collect();
    let floor = term_floor(query_terms);

    let best_vector = hits
        .iter()
        .filter_map(|hit| hit.vector_score)
        .fold(None::<f32>, |best, score| {
            Some(best.map_or(score, |top: f32| top.max(score)))
        });

    let mut strict_kept = Vec::new();
    let mut strict_dropped = Vec::new();
    for (index, hit) in hits.iter().enumerate() {
        // Vacuous queries ground everything; the floor only binds real atoms.
        // The margin binds every vector hit, grounded or not: far below the
        // best vector evidence is a relative quality signal, not a verdict.
        let grounded = query_terms.is_empty() || grounded_counts[index] >= floor;
        let margin_ok = match (hit.vector_score, best_vector) {
            (Some(score), Some(best)) if score.is_finite() && best.is_finite() => {
                score >= best - vector_margin
            }
            _ => true,
        };
        if grounded && margin_ok {
            strict_kept.push(index);
        } else {
            strict_dropped.push(index);
        }
    }

    let kept_refs: Vec<&GroundedHit> = strict_kept.iter().map(|i| &hits[*i]).collect();
    let coverage = subject_coverage(query_terms, &kept_refs);
    // Naming refusal stands even when fail-open rescues emptiness: it guards
    // against misleading answers, while fail-open only guards against silence.
    let empty_kept = strict_kept.is_empty();
    let naming_fire = !empty_kept && coverage == 0.0;

    // The doctrine is measured fail-open-blind; fail-open only changes what
    // strict mode serves, never what shadow tallies.
    let mut doctrine_reasons = Vec::new();
    if naming_fire {
        doctrine_reasons.push("no kept row names the query subject".to_string());
    }
    if empty_kept {
        doctrine_reasons.push(format!(
            "no kept rows after grounding (floor {floor}, margin {vector_margin})"
        ));
    }
    if !doctrine_reasons.is_empty() {
        let rungs: Vec<String> = attempted.iter().map(|rung| format!("{rung:?}")).collect();
        doctrine_reasons.push(format!("attempted rungs: {}", rungs.join("+")));
    }
    let doctrine_abstains = !doctrine_reasons.is_empty();

    if policy.strict {
        // Naming refusal and fail-closed emptiness share one refusal shape.
        if naming_fire || (empty_kept && !policy.fail_open) {
            GateDecision {
                kept: Vec::new(),
                dropped: (0..hits.len()).collect(),
                would_abstain: true,
                abstain_reasons: doctrine_reasons,
                grounded_counts,
            }
        } else {
            GateDecision {
                kept: if empty_kept {
                    (0..hits.len()).collect()
                } else {
                    strict_kept
                },
                dropped: if empty_kept {
                    Vec::new()
                } else {
                    strict_dropped
                },
                would_abstain: false,
                abstain_reasons: Vec::new(),
                grounded_counts,
            }
        }
    } else {
        GateDecision {
            kept: (0..hits.len()).collect(),
            dropped: strict_dropped,
            would_abstain: doctrine_abstains,
            abstain_reasons: doctrine_reasons,
            grounded_counts,
        }
    }
}
