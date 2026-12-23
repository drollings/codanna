//! Substantiation precedence: one shared rule, two render homes.
//!
//! `decide_pool` owns the native `substantiation_of` precedence exactly:
//! documentation substantiates on its own, an unjudged pool falls back to
//! top-row content, otherwise the grounding gate's own doubt vetoes even a
//! partial row, and judge labels rank rows without overriding gate
//! abstention. Native `explain::substantiation_of` and the generic
//! `CodannaSubstantiationPolicy` below both run this helper; neither keeps
//! a second precedence table.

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
/// Effective labels (last relevance advisory, else payload snapshot mark)
/// reproduce `substantiation_of` exactly, including the unjudged-pool
/// top-row rule and gate-abstention veto. No second precedence table.
pub struct CodannaSubstantiationPolicy;

impl fluent_grounding::grounded::SubstantiationPolicy for CodannaSubstantiationPolicy {
    fn substantiate(
        &self,
        input: fluent_grounding::grounded::SubstantiationInput<'_>,
    ) -> fluent_grounding::grounded::Substantiation {
        use crate::explain::adapter::payload::CodannaPayloadCodec;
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
            PoolKind::Grounded => fluent_grounding::grounded::Substantiation::Grounded,
            PoolKind::DocsOnly => fluent_grounding::grounded::Substantiation::DocsOnly,
            PoolKind::Ungrounded => {
                fluent_grounding::grounded::Substantiation::Ungrounded { reasons }
            }
        }
    }
}

/// Serving requires a verified witness for narrative. The legacy policy
/// remains available to calibration fixtures with synthetic records. The
/// optional prose gate additionally requires the named relevant-row floor
/// from `crate::explain::policy`; disabled reproduces legacy exactly.
pub(crate) struct VerifiedSubstantiation {
    pub(crate) prose_gate: bool,
}

impl fluent_grounding::grounded::SubstantiationPolicy for VerifiedSubstantiation {
    fn substantiate(
        &self,
        input: fluent_grounding::grounded::SubstantiationInput<'_>,
    ) -> fluent_grounding::grounded::Substantiation {
        use fluent_grounding::grounded::Substantiation;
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
        if self.prose_gate {
            use crate::explain::adapter::payload::CodannaPayloadCodec;
            use crate::explain::policy::{ProseDecision, ProseFacts, gated_prose_decision};
            let mut relevant = 0usize;
            let mut partial = 0usize;
            for record in input.records.iter() {
                match CodannaPayloadCodec::effective_judge_label(record).as_deref() {
                    Some("relevant") => relevant += 1,
                    Some("partial") => partial += 1,
                    _ => {}
                }
            }
            let facts = ProseFacts {
                relevant,
                partial,
                docs_present: !input.docs.is_empty(),
                doctrine_abstained: input.grounding.abstained,
            };
            if let ProseDecision::Withhold { reason } = gated_prose_decision(true, &facts) {
                return Substantiation::Ungrounded {
                    reasons: vec![reason.to_string()],
                };
            }
        }
        CodannaSubstantiationPolicy.substantiate(input)
    }
}
