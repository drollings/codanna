//! Routing table: intent labels plus the searches serving each one.
//!
//! Deterministic only; the planner never dials and never judges.

use crate::query::Intent;

/// Planned evidence: classified intent plus serving searches.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ExplainPlan {
    /// Question as asked.
    pub query: String,
    /// Routing target label.
    pub intent: String,
    /// Steering confidence: self-doubt until calibration earns it.
    pub confidence: f32,
    /// Significant terms minus routing signal words.
    pub subject: Vec<String>,
    /// Search verbs that would serve this intent, in run order.
    pub planned_searches: Vec<String>,
}

/// Stable label for one routing target.
#[must_use]
pub fn intent_label(intent: Intent) -> &'static str {
    intent.label()
}

/// Searches serving one intent; fixed table, never a model verdict.
#[must_use]
pub fn planned_searches(intent: Intent) -> Vec<&'static str> {
    match intent {
        Intent::Exact => vec!["find_symbol"],
        Intent::Definition => vec!["find_symbol", "search_symbols"],
        Intent::CallerSeeking => vec!["find_callers", "get_calls"],
        Intent::Conceptual => vec!["semantic_search_with_context"],
        Intent::Orientation => vec!["project_card"],
        Intent::Unknown => vec!["search_symbols", "semantic_search_with_context"],
    }
}

/// Classify the question into a plan; blank questions are usage errors.
pub fn plan(query_words: &[String]) -> Result<ExplainPlan, String> {
    plan_with_intent(query_words, true)
}

/// Classify into a plan while honoring the explicit intent-routing control.
pub fn plan_with_intent(
    query_words: &[String],
    intent_enabled: bool,
) -> Result<ExplainPlan, String> {
    plan_with_gates(query_words, intent_enabled, false)
}

/// Classify into a plan with the optional orientation artifact guard.
pub fn plan_with_gates(
    query_words: &[String],
    intent_enabled: bool,
    orientation_artifact_guard_enabled: bool,
) -> Result<ExplainPlan, String> {
    let query = query_words.join(" ");
    if query.trim().is_empty() {
        return Err("explain requires a question".to_string());
    }
    let verdict = crate::query::classify_with_gates(
        &query,
        intent_enabled,
        orientation_artifact_guard_enabled,
    );
    // File-shaped questions list members; the search table never serves them.
    let planned = if super::docs::document_path(&query).is_some() {
        vec!["document-path".to_string()]
    } else if crate::query::is_path_query(&query) {
        vec!["file-scope".to_string()]
    } else {
        planned_searches(verdict.intent)
            .into_iter()
            .map(str::to_string)
            .collect()
    };
    Ok(ExplainPlan {
        query,
        intent: intent_label(verdict.intent).to_string(),
        confidence: verdict.confidence,
        subject: verdict.subject,
        planned_searches: planned,
    })
}

/// Classify into a plan using the effective recall routing configuration.
pub fn plan_with_recall_config(
    query_words: &[String],
    recall: &crate::config::RecallConfig,
) -> Result<ExplainPlan, String> {
    plan_with_gates(
        query_words,
        recall.intent,
        recall.orientation_artifact_guard,
    )
}

/// Text render of the plan, one fact per line.
#[must_use]
pub fn render_text(plan: &ExplainPlan) -> String {
    let subject = if plan.subject.is_empty() {
        "(none)".to_string()
    } else {
        plan.subject.join(", ")
    };
    format!(
        "explain: {:?} -> {} (confidence {:.2})\nsubject: {subject}\nplanned searches: {}",
        plan.query,
        plan.intent,
        plan.confidence,
        plan.planned_searches.join(", "),
    )
}

/// JSON render of the plan; same rows as the text twin.
#[must_use]
pub fn render_json(plan: &ExplainPlan) -> serde_json::Value {
    // Round at the choke point: f32 widens to nine digits in JSON.
    let confidence = (f64::from(plan.confidence) * 100.0).round() / 100.0;
    serde_json::json!({
        "query": plan.query,
        "intent": plan.intent,
        "confidence": confidence,
        "subject": plan.subject,
        "planned_searches": plan.planned_searches,
    })
}
