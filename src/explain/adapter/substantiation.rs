//! Substantiation precedence: one shared rule and one adapter policy.
//!
//! `decide_pool` owns the substantiation precedence exactly:
//! documentation substantiates on its own, an unjudged pool falls back to
//! top-row content, otherwise the grounding gate's own doubt vetoes even a
//! partial row, and judge labels rank rows without overriding gate
//! abstention. `CodannaSubstantiationPolicy` is the only policy: serving
//! adds the live-witness/abstention vetoes and optional prose gate before
//! delegating to the same helper; measuring fixtures construct it without
//! those serving checks. No second policy or precedence table exists.

/// Outcome kinds shared by both homes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolKind {
    /// The pool earns prose/digest.
    Grounded,
    /// Documentation answers on its own.
    DocsOnly,
    /// The pool earns no narrative; reasons are checkable.
    Ungrounded,
}

/// Facts one precedence evaluation reads; both homes build these from
/// their own pool shape.
#[derive(Debug, Clone)]
pub struct PoolFacts {
    /// Served docs substantiate on their own when non-empty.
    pub docs_present: bool,
    /// Some row carries a relevance verdict (any rung; labels only).
    pub judged_ran: bool,
    /// Some row was judged relevant or partial.
    pub has_usable: bool,
    /// The grounding gate abstained over this pool.
    pub doctrine_abstained: bool,
    /// Gate refusal reasons, possibly empty.
    pub doctrine_reasons: Vec<String>,
    /// The top served row is empty (pool non-empty check is the caller's).
    pub pool_empty: bool,
    /// The top served row carries content.
    pub top_contentful: bool,
}

/// Evaluate the shared precedence: `(kind, reasons)`.
#[must_use]
pub fn decide_pool(facts: &PoolFacts) -> (PoolKind, Vec<String>) {
    if facts.docs_present {
        return (PoolKind::DocsOnly, Vec::new());
    }
    if !facts.judged_ran {
        if facts.pool_empty {
            let mut reasons = facts.doctrine_reasons.clone();
            if reasons.is_empty() {
                reasons.push("no evidence".to_string());
            }
            return (PoolKind::Ungrounded, reasons);
        }
        if facts.top_contentful {
            return (PoolKind::Grounded, Vec::new());
        }
        return (
            PoolKind::Ungrounded,
            vec!["no judged rows and the top row carries no content".to_string()],
        );
    }
    if facts.doctrine_abstained {
        let mut reasons = facts.doctrine_reasons.clone();
        if reasons.is_empty() {
            reasons.push("grounding abstained".to_string());
        }
        return (PoolKind::Ungrounded, reasons);
    }
    if facts.has_usable {
        return (PoolKind::Grounded, Vec::new());
    }
    (
        PoolKind::Ungrounded,
        vec!["no served row was judged relevant".to_string()],
    )
}

/// Labels that count as a relevance verdict or a usable row.
#[must_use]
pub fn is_verdict(label: &str) -> bool {
    matches!(label, "relevant" | "partial" | "irrelevant")
}

/// Adapter substantiation policy: native precedence over the generic pool.
///
/// One policy owns both homes: serving adds the live-witness/abstention
/// vetoes and optional prose gate, then every home runs the shared
/// [`decide_pool`] precedence. Measuring fixtures construct with
/// [`CodannaSubstantiationPolicy::measuring`]; serving constructs with
/// [`CodannaSubstantiationPolicy::serving`]. Effective labels (last
/// relevance advisory, else payload snapshot mark) reproduce
/// `substantiation_of` exactly, including the unjudged-pool top-row rule
/// and gate-abstention veto. No second policy or precedence table.
#[derive(Debug, Clone, Copy, Default)]
pub struct CodannaSubstantiationPolicy {
    require_verified: bool,
    prose_gate: bool,
}

impl CodannaSubstantiationPolicy {
    /// Legacy measuring policy for synthetic/calibration fixtures.
    #[must_use]
    pub fn measuring() -> Self {
        Self::default()
    }

    /// Serving policy: live-witness requirement, abstention veto, and the
    /// opt-in prose gate over the shared precedence.
    #[must_use]
    pub fn serving(prose_gate: bool) -> Self {
        Self {
            require_verified: true,
            prose_gate,
        }
    }
}

impl fluent_grounding::grounded::SubstantiationPolicy for CodannaSubstantiationPolicy {
    fn substantiate(
        &self,
        input: fluent_grounding::grounded::SubstantiationInput<'_>,
    ) -> fluent_grounding::grounded::Substantiation {
        use crate::explain::adapter::payload::CodannaPayloadCodec;
        use fluent_grounding::grounded::Substantiation;

        if self.require_verified {
            if input.docs.is_empty()
                && !input.records.is_empty()
                && !input
                    .records
                    .iter()
                    .any(|record| record.freshness.is_fresh())
            {
                return Substantiation::Ungrounded {
                    reasons: vec!["no served code citation verified against live bytes".into()],
                };
            }
            if input.docs.is_empty() && input.grounding.abstained {
                return Substantiation::Ungrounded {
                    reasons: input.grounding.reasons.clone(),
                };
            }
        }

        let labels: Vec<Option<String>> = input
            .records
            .iter()
            .map(CodannaPayloadCodec::effective_judge_label)
            .collect();
        let judged_ran = labels.iter().flatten().any(|label| is_verdict(label));
        let has_usable = labels
            .iter()
            .flatten()
            .any(|label| matches!(label.as_str(), "relevant" | "partial"));

        if self.prose_gate {
            use crate::explain::policy::{ProseDecision, ProseFacts, gated_prose_decision};
            let mut relevant = 0usize;
            let mut partial = 0usize;
            let mut has_verdicts = false;
            for label in labels.iter().flatten() {
                match label.as_str() {
                    "relevant" => {
                        relevant += 1;
                        has_verdicts = true;
                    }
                    "partial" => {
                        partial += 1;
                        has_verdicts = true;
                    }
                    "irrelevant" => {
                        has_verdicts = true;
                    }
                    _ => {}
                }
            }
            let facts = ProseFacts {
                relevant,
                partial,
                docs_present: !input.docs.is_empty(),
                doctrine_abstained: input.grounding.abstained,
                has_verdicts,
            };
            if let ProseDecision::Withhold { reason } = gated_prose_decision(true, &facts) {
                return Substantiation::Ungrounded {
                    reasons: vec![reason.to_string()],
                };
            }
        }

        let top_contentful = input
            .records
            .first()
            .is_some_and(|record| input.projection.contentful(record));
        let facts = PoolFacts {
            docs_present: !input.docs.is_empty(),
            judged_ran,
            has_usable,
            doctrine_abstained: input.grounding.abstained,
            doctrine_reasons: input.grounding.reasons.clone(),
            pool_empty: input.records.is_empty(),
            top_contentful,
        };
        let (kind, reasons) = decide_pool(&facts);
        match kind {
            PoolKind::Grounded => Substantiation::Grounded,
            PoolKind::DocsOnly => Substantiation::DocsOnly,
            PoolKind::Ungrounded => Substantiation::Ungrounded { reasons },
        }
    }
}
