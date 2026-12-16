//! Grounding adapter: term floor and subject naming.
//!
//! The default policy mirrors the native gate floor (half clamped `[1,3]`)
//! with subject naming required, fail-open on empty. The strict
//! `CodannaGroundingPolicy` below wraps the native `apply_gate` semantics
//! (camel-subtoken grounding, vector margin, subject naming) so generic
//! evaluation twins serving bytes without a second vocabulary.
//! Serving wires `pass_through_with_doctrine`: the abstention verdict
//! is leg-owned (measured inside the recall legs and carried by the
//! shared retrieval bundle), so the engine must not re-measure it over
//! the served set — the policy replays the leg verdict verbatim;
//! calibration and unit paths keep the measuring constructors.

use fluent_grounding::grounded::{
    GroundingInput, GroundingOutcome, GroundingPolicy, TermCoveragePolicy, TermFloor,
};

/// Default Codanna grounding: half the subject terms, clamped.
#[must_use]
pub fn default_policy() -> TermCoveragePolicy {
    TermCoveragePolicy {
        floor: TermFloor::HalfClamped { min: 1, max: 3 },
        require_subject: true,
        fail_open_empty: true,
    }
}

/// Strict adapter over the native grounding gate.
///
/// Builds `GroundedHit`s from the record payload (symbol/signature/doc plus
/// optional `vector_score`) and evaluates them with the shared
/// `apply_gate` in shadow mode (`fail_open: true, strict: false`): keep-all
/// with strict drops tallied and doctrine abstention measured. The engine's
/// `GroundingMode::Enforce` owns withholding; this policy only measures.
/// Fusion reuses the shared RRF kernel (`vector_math::rrf_term` with
/// `vector_math::DEFAULT_RRF_K`, composed by `vector_search::math` and the
/// query `rrf_fuse` helpers); the margin default matches serving config
/// (`recall.vector_margin = 0.2`).
pub struct CodannaGroundingPolicy {
    vector_margin: f32,
    /// File listings serve unmeasured: native never runs the grounding
    /// gate on the file-scope arm, so doctrine stays clear.
    measure: bool,
    /// Leg-measured doctrine carried from the shared retrieval bundle.
    /// Serving never re-measures the gate over the served set (the
    /// verdict is owned by the recall legs); this outcome simply
    /// replays the leg verdict so substantiation vetoes narration and
    /// doctrine provenance twins native exactly.
    doctrine_abstained: bool,
    doctrine_reasons: Vec<String>,
}

impl Default for CodannaGroundingPolicy {
    fn default() -> Self {
        Self {
            vector_margin: 0.2,
            measure: true,
            doctrine_abstained: false,
            doctrine_reasons: Vec::new(),
        }
    }
}

impl CodannaGroundingPolicy {
    /// Build with the configured vector margin from settings.
    ///
    /// The single settings-owned constructor: no hard-coded duplicate
    /// default lives on the production path.
    #[must_use]
    pub fn from_settings(settings: &crate::config::Settings) -> Self {
        Self {
            vector_margin: settings.recall.vector_margin,
            measure: true,
            doctrine_abstained: false,
            doctrine_reasons: Vec::new(),
        }
    }

    /// Build with an explicit vector margin.
    #[must_use]
    pub fn with_margin(vector_margin: f32) -> Self {
        Self {
            vector_margin,
            measure: true,
            doctrine_abstained: false,
            doctrine_reasons: Vec::new(),
        }
    }

    /// Pass-through for pools native never gates (file listings).
    #[must_use]
    pub fn pass_through() -> Self {
        Self {
            vector_margin: 0.2,
            measure: false,
            doctrine_abstained: false,
            doctrine_reasons: Vec::new(),
        }
    }

    /// Serving pass-through replaying the leg-measured doctrine from
    /// the shared retrieval bundle: rows always keep (shadow), but the
    /// abstention verdict and reasons twin native exactly.
    #[must_use]
    pub fn pass_through_with_doctrine(abstained: bool, mut reasons: Vec<String>) -> Self {
        if !abstained {
            reasons.clear();
        }
        Self {
            vector_margin: 0.2,
            measure: false,
            doctrine_abstained: abstained,
            doctrine_reasons: reasons,
        }
    }

    /// Shared-kernel proof: RRF fusion over the same kernel serving code
    /// uses (`vector_math::rrf_term` / `DEFAULT_RRF_K`).
    #[must_use]
    pub fn rrf_proof() -> (f64, f64) {
        let term = vector_math::rrf_term(vector_math::DEFAULT_RRF_K, 1);
        (term, vector_math::DEFAULT_RRF_K)
    }
}

impl GroundingPolicy for CodannaGroundingPolicy {
    fn validate(&self) -> Result<(), String> {
        if !self.vector_margin.is_finite() || self.vector_margin < 0.0 {
            return Err(format!(
                "vector_margin must be a finite non-negative number, got {}",
                self.vector_margin
            ));
        }
        Ok(())
    }

    fn evaluate(&self, input: GroundingInput<'_>) -> GroundingOutcome {
        // Serving policy (measure=false): keep every row, replay the
        // leg-measured doctrine verdict from the bundle. Empty pools
        // with no leg verdict stay clear (abstention measures a refused
        // pool, not an absent one); file listings never carry leg
        // doctrine, so they stay clear here too.
        if !self.measure {
            return GroundingOutcome {
                kept: (0..input.records.len()).collect(),
                dropped: Vec::new(),
                would_abstain: self.doctrine_abstained,
                reasons: self.doctrine_reasons.clone(),
                coverage: vec![0; input.records.len()],
            };
        }
        if input.records.is_empty() {
            return GroundingOutcome {
                kept: Vec::new(),
                dropped: Vec::new(),
                would_abstain: false,
                reasons: Vec::new(),
                coverage: Vec::new(),
            };
        }
        // Project each record to the native hit shape the gate reads via
        // the single typed codec (no ad-hoc JSON readers here).
        let hits: Vec<crate::query::GroundedHit> = input
            .records
            .iter()
            .map(|record| {
                let Some(payload) =
                    crate::grounding_adapter::payload::CodannaPayloadCodec::decode_item(
                        &record.payload,
                    )
                else {
                    return crate::query::GroundedHit {
                        id: record.id.as_str().to_string(),
                        name: record.title.clone().unwrap_or_default(),
                        content: record.text.clone(),
                        doc: String::new(),
                        vector_score: None,
                        edge_names: Vec::new(),
                    };
                };
                let mut edge_names = payload.callers.clone();
                edge_names.extend(payload.callees.iter().cloned());
                crate::query::GroundedHit {
                    id: record.id.as_str().to_string(),
                    name: payload.symbol.clone(),
                    content: payload.signature.clone(),
                    doc: payload.doc.clone(),
                    vector_score: payload.vector_score,
                    edge_names,
                }
            })
            .collect();
        // Shadow measurement matches the recall gate discipline: fail-open,
        // never strict here. Enforce lives in `GroundingMode`.
        let decision = crate::query::gate::apply_gate(
            &hits,
            input.terms,
            self.vector_margin,
            &crate::query::GatePolicy {
                fail_open: true,
                strict: false,
            },
            &[],
        );
        // Map the gate tallies onto the generic outcome: kept=all in shadow,
        // dropped=strict drops, abstention=reasons. Coverage reuses the
        // native grounded counts.
        let kept: Vec<usize> = (0..input.records.len()).collect();
        GroundingOutcome {
            kept,
            dropped: decision.dropped,
            would_abstain: decision.would_abstain,
            reasons: decision.abstain_reasons,
            coverage: decision.grounded_counts,
        }
    }
}
