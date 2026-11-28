//! Enforced composition: ladder order, capability boost, naming demotion.
//!
//! Pure over judged rows; facades fetch and map, renders project the
//! partition. Suppression is a switch: the doctrine is always measured,
//! serving drops and abstains only when earned.

use super::gate::{GatePolicy, GroundedHit, apply_gate, row_names_subject};
use super::recall::Rung;

/// Additive marker for demoted rows in both renders.
pub const DEMOTED_MARKER: &str = "relevance: partial";

/// Machine-readable demotion value for JSON twin rows.
pub const DEMOTED_RELEVANCE: &str = "partial";

/// Enforced row sets in serving order: firm, demoted tail, unjudged tail.
///
/// With suppression off, nothing is withheld: kept covers every judged row
/// and `dropped` only reports what strict doctrine would drop. Serving
/// wires suppression off until calibration earns it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Enforced {
    /// Firm hits, input-relative order.
    pub firm: Vec<usize>,
    /// Grounded but unnamed hits, input-relative order.
    pub demoted: Vec<usize>,
    /// Judged hits withheld (empty unless suppression is on).
    pub dropped: Vec<usize>,
    /// Beyond-cap hits, input-relative order.
    pub unjudged: Vec<usize>,
    /// Serving abstains: nothing served but the reasons.
    pub abstained: bool,
    /// Serving reasons when abstained.
    pub reasons: Vec<String>,
    /// What the strict doctrine said, regardless of suppression.
    pub doctrine_abstained: bool,
    /// Doctrine reasons, always measured.
    pub doctrine_reasons: Vec<String>,
    /// Grounded counts per judged hit, for audit and debug.
    pub grounded: Vec<usize>,
}

impl Enforced {
    /// Deterministic view for golden diffs.
    #[must_use]
    pub fn stable_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// Compose the enforced ranking.
///
/// `suppress` wires drops and abstains into serving; without it the gate
/// only measures (firm/demoted split still applies) and everything serves.
/// Suppression stays unwired until calibration earns it.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn enforce_ranking(
    hits: &[GroundedHit],
    terms: &[String],
    margin: f32,
    max_candidates: usize,
    attempted: &[Rung],
    query_caps: &[String],
    row_caps: &[Vec<String>],
    suppress: bool,
) -> Enforced {
    let cap = max_candidates.max(1);
    // Capability boost first: shared domains float up, order otherwise kept.
    // Boosting before the cap lets problem-domain matches enter the judged
    // set; the gate still vets everything judged, so boost never serves junk.
    let mut boosted_order: Vec<usize> = (0..hits.len()).collect();
    boosted_order.sort_by_key(|index| {
        let overlap = row_caps
            .get(*index)
            .map(|domains| {
                domains
                    .iter()
                    .filter(|d| query_caps.iter().any(|q| q == *d))
                    .count()
            })
            .unwrap_or(0);
        (std::cmp::Reverse(overlap), *index)
    });
    let judged_count = cap.min(boosted_order.len());
    let judged_order: Vec<usize> = boosted_order.iter().take(judged_count).copied().collect();
    // Unjudged keep ladder (input) relative order, not boosted order.
    let mut unjudged: Vec<usize> = boosted_order.iter().skip(judged_count).copied().collect();
    unjudged.sort_unstable();

    let boosted: Vec<GroundedHit> = judged_order
        .iter()
        .map(|index| hits[*index].clone())
        .collect();
    let decision = apply_gate(
        &boosted,
        terms,
        margin,
        &GatePolicy {
            fail_open: false,
            strict: true,
        },
        attempted,
    );
    let doctrine_abstained = decision.would_abstain;
    let doctrine_reasons = decision.abstain_reasons.clone();

    if suppress && doctrine_abstained {
        return Enforced {
            firm: Vec::new(),
            demoted: Vec::new(),
            dropped: judged_order.clone(),
            unjudged,
            abstained: true,
            reasons: doctrine_reasons,
            doctrine_abstained: true,
            doctrine_reasons: decision.abstain_reasons.clone(),
            grounded: decision.grounded_counts.clone(),
        };
    }
    // Without suppression every judged row serves; naming still demotes.
    // With suppression, drops vanish and the kept split the same way.
    let served: Vec<usize> = if suppress {
        decision.kept.clone()
    } else {
        (0..judged_order.len()).collect()
    };
    let mut firm = Vec::new();
    let mut demoted = Vec::new();
    for kept in served {
        let original = judged_order[kept];
        if row_names_subject(terms, &boosted[kept]) {
            firm.push(original);
        } else {
            demoted.push(original);
        }
    }
    firm.sort_unstable();
    demoted.sort_unstable();
    let mut dropped: Vec<usize> = if suppress {
        decision
            .dropped
            .iter()
            .map(|kept| judged_order[*kept])
            .collect()
    } else {
        Vec::new()
    };
    dropped.sort_unstable();
    Enforced {
        firm,
        demoted,
        unjudged,
        dropped,
        abstained: false,
        reasons: Vec::new(),
        doctrine_abstained,
        doctrine_reasons,
        grounded: decision.grounded_counts.clone(),
    }
}
