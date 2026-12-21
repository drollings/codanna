//! Rescue adapter: native thin-pool trigger, mapper, and context.
//!
//! Mirrors the native rescue rule exactly: thin pools (empty, bare top,
//! judge-dismissed, or fixture-path arrivals) on conceptual/unknown routes
//! earn one bounded rescue round; healthy pools never fire. Terms map to
//! a distinct `rescue-recall` lookup identity carrying the routed term in
//! opaque params, so the engine dedupe never re-runs a first-pass lookup
//! and caps new work. The context builder renders native follow-up
//! content (ledger, card/docs, weak rows, gaps) from typed payloads with
//! no index retrieval and no persistence.

use fluent_grounding::grounded::{
    Plan, RescueContext, RescueContextInput, RescueContextOutcome, RescueMapper, RescueTrigger,
};
use serde_json::json;

use crate::explain::adapter::payload::CodannaPayloadCodec;

/// Native thin-pool rule over the generic answer.
///
/// Empty pools fire; a pool the judge found usable never fires; a pool the
/// judge read and dismissed entirely fires; otherwise the top row must be
/// bare (no signature or doc) or a fixture-path arrival. Conceptual and
/// unknown routes only — resolution, card, file, and caller routes never
/// rescue. Mirrors `evidence::is_thin` branch for branch.
pub struct CodannaRescueTrigger;

impl RescueTrigger for CodannaRescueTrigger {
    fn should_rescue(
        &self,
        answer: &fluent_grounding::grounded::GroundedAnswer,
        plan: &Plan,
    ) -> bool {
        if !matches!(plan.route.as_str(), "conceptual" | "unknown") {
            return false;
        }
        if !answer.docs.is_empty() {
            return false;
        }
        if answer.provenance.grounding.abstained {
            return true;
        }
        if answer.records.is_empty() {
            return true;
        }
        let labels: Vec<Option<String>> = answer
            .records
            .iter()
            .map(CodannaPayloadCodec::effective_judge_label)
            .collect();
        let usable = labels
            .iter()
            .flatten()
            .any(|label| matches!(label.as_str(), "relevant" | "partial"));
        if usable {
            return false;
        }
        let dismissed = labels.iter().flatten().any(|label| label == "irrelevant");
        if dismissed {
            return true;
        }
        match answer.records.first() {
            Some(top) => {
                let Some(payload) = CodannaPayloadCodec::decode_item(&top.payload) else {
                    return true;
                };
                let bare = payload.signature.trim().is_empty() && payload.doc.trim().is_empty();
                bare || crate::explain::evidence::is_fixture_path(&payload.file)
            }
            None => true,
        }
    }
}

/// Rescue lookup identity: one `rescue-recall` lookup per routed term.
///
/// The routed term rides in opaque params, so the engine dedupe treats
/// each term as distinct new work, never re-runs a first-pass lookup
/// (different name and params), and caps the round at `max_new`.
pub struct CodannaRescueMapper;

impl RescueMapper for CodannaRescueMapper {
    fn lookup_for_term(&self, term: &str) -> Option<fluent_grounding::grounded::PlannedLookup> {
        if term.trim().is_empty() {
            return None;
        }
        Some(
            fluent_grounding::grounded::PlannedLookup::new("rescue-recall")
                .with_params(json!({ "term": term })),
        )
    }
}

/// Adapter rescue context: native follow-up content from typed payloads.
///
/// Renders the ledger (intent, planned searches, judged distribution),
/// the served project docs, weak rows, and known gaps — the same sections
/// native `followup_context` assembles — from the request payloads and
/// plan alone, with no index retrieval, no file reads, and no
/// persistence. The engine hands the built context to chat
/// interpretation exactly once.
#[derive(Debug, Default, Clone, Copy)]
pub struct CodannaRescueContext;

/// Include the strongest live documentation leads even when they did not
/// qualify as direct answers. They can suggest a probe, never a verdict.
pub(crate) struct InvestigationRescueContext(pub Vec<crate::explain::docs::DocSection>);

impl RescueContext for InvestigationRescueContext {
    fn context(&self, input: RescueContextInput<'_>) -> RescueContextOutcome {
        let mut outcome = rescue_context(input, true);
        if let Some(lead) = self.0.first() {
            let context = format!(
                "Documentation lead (live excerpt):\n{}\n{}\n\n{}",
                lead.citation(),
                lead.text,
                outcome.context
            );
            outcome.context = crate::decision::truncate_excerpt(
                &context,
                crate::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
            );
        }
        outcome
    }
}

impl RescueContext for CodannaRescueContext {
    fn context(&self, input: RescueContextInput<'_>) -> RescueContextOutcome {
        rescue_context(input, false)
    }
}

fn rescue_context(input: RescueContextInput<'_>, verified_only: bool) -> RescueContextOutcome {
    let items: Vec<crate::explain::evidence::EvidenceItem> = input
        .records
        .iter()
        .map(crate::explain::adapter::answer::evidence_item_from_record)
        .collect();
    let docs: Vec<crate::explain::docs::DocSection> = input
        .docs
        .iter()
        .map(crate::explain::adapter::answer::doc_section_from_record)
        .collect();
    let intent = match input.plan.route.as_str() {
        "exact" => crate::query::Intent::Exact,
        "definition" => crate::query::Intent::Definition,
        "caller_seeking" => crate::query::Intent::CallerSeeking,
        "conceptual" => crate::query::Intent::Conceptual,
        "orientation" => crate::query::Intent::Orientation,
        _ => crate::query::Intent::Unknown,
    };
    // Weak rows mirror the native ledger inputs: signature/doc heads
    // with judge labels and rungs, capped like serving.
    let mut judged_dist = std::collections::BTreeMap::new();
    for item in &items {
        let label = item
            .judge
            .as_ref()
            .map(|mark| mark.label.as_str())
            .unwrap_or("unjudged");
        *judged_dist.entry(label).or_insert(0usize) += 1;
    }
    let dist = judged_dist
        .iter()
        .map(|(label, count)| format!("{label}:{count}"))
        .collect::<Vec<_>>()
        .join(",");
    let ledger = format!(
        "Ledger (orientation only, never emit as terms):\nintent: {}\nplanned: {}\nrecall: {}\njudged: {} of {} [{}]\nscope: multi-symbol domain: general\n",
        input.plan.route,
        crate::explain::plan::planned_searches(intent).join(","),
        "rescue",
        items.len(),
        items.len(),
        dist,
    );
    // Project card/docs from already-served sections (no retrieval).
    let mut card = String::from("Project:\n");
    for doc in docs.iter().take(4) {
        card.push_str(&format!("{} :: {}\n{}\n", doc.file, doc.heading, doc.text));
    }
    let card = crate::decision::truncate_excerpt(&card, 1_200);
    let mut code = String::from("Project:\n");
    code.push_str(&card);
    code.push_str("\nWeak results:\n");
    let weak: Vec<_> = items
        .iter()
        .filter(|item| !verified_only || item.freshness == crate::query::Freshness::Fresh)
        .take(8)
        .cloned()
        .collect();
    code.push_str(&crate::explain::adapter::prompts::weak_rows_listing(&weak));
    code.push_str("Known gaps:\n");
    for gap in input.gaps.iter().take(5) {
        code.push_str(&crate::query::gap_line(&crate::query::Gap {
            kind: gap.kind.as_str().to_string(),
            detail: gap.detail.clone(),
        }));
        code.push('\n');
    }
    let code = crate::decision::truncate_excerpt(
        &code,
        crate::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
    );
    let full = format!("{ledger}\nCode context (emit terms verbatim from here only):\n{code}");
    let full = crate::decision::truncate_excerpt(
        &full,
        crate::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
    );
    RescueContextOutcome {
        context: full,
        gaps: Vec::new(),
    }
}
