//! Planner adapter: native classification onto generic `Plan`.
//!
//! Pure and synchronous over `Query`: no index reads, no dials. Route is the
//! intent label, terms are the classifier subject, lookups are the serving
//! searches in run order. Confidence carries through as self-doubt only.

use fluent_grounding::grounded::{Plan, PlannedLookup, Query};

/// Map one classified verdict onto a bounded generic plan.
fn map_verdict(
    query_text: &str,
    intent_label: &str,
    confidence: f32,
    subject: Vec<String>,
    planned_searches: Vec<String>,
) -> Plan {
    let mut generic = Plan::new(query_text.to_string(), intent_label.to_string());
    generic.confidence = f64::from(confidence);
    generic.terms = subject;
    generic.lookups = planned_searches
        .iter()
        .map(PlannedLookup::new)
        .collect();
    generic
}

/// Map an explain plan onto a bounded generic plan (oracle helper).
///
/// Thin compatibility over the same mapping the production planner uses;
/// tests prefer the pure `CodannaPlanner` path below.
#[must_use]
pub fn to_generic_plan(plan: &crate::cli::commands::explain::plan::ExplainPlan) -> Plan {
    map_verdict(
        &plan.query,
        &plan.intent,
        plan.confidence,
        plan.subject.clone(),
        plan.planned_searches.clone(),
    )
}

/// Build a generic query from question text and subject terms.
#[must_use]
pub fn to_generic_query(question: &str, terms: &[String]) -> Query {
    Query::new(question.to_string()).with_terms(terms.iter().cloned())
}

/// Production planner: pure classification over `Query`, no fixtures.
#[derive(Debug, Default, Clone, Copy)]
pub struct CodannaPlanner;

impl CodannaPlanner {
    /// Build the production planner.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl fluent_grounding::grounded::Planner for CodannaPlanner {
    fn plan(
        &self,
        query: &fluent_grounding::grounded::Query,
    ) -> Result<fluent_grounding::grounded::Plan, fluent_grounding::grounded::PlanError> {
        if query.is_blank() {
            return Err(fluent_grounding::grounded::PlanError::EmptyQuery);
        }
        let verdict = crate::query::classify(&query.text);
        let planned = if crate::query::is_path_query(&query.text) {
            vec!["file-scope".to_string()]
        } else {
            crate::cli::commands::explain::plan::planned_searches(verdict.intent)
                .into_iter()
                .map(str::to_string)
                .collect()
        };
        let subject = if query.terms.is_empty() {
            verdict.subject
        } else {
            query.terms.clone()
        };
        Ok(map_verdict(
            &query.text,
            verdict.intent.label(),
            verdict.confidence,
            subject,
            planned,
        ))
    }
}
