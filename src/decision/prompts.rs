//! Single prompt renderer plus the recall wire-body compat shim.
//!
//! All prompt text flows through `render_question`. The recall shim
//! builds the legacy wire body from the pinned spec so the bytes stay
//! identical while the spec owns the words.

use fluent_llm::decision::{Question, QuestionSpec};
use serde_json::Value;

use super::points::DecisionPoint;
use crate::config::Settings;

/// Render one question state-first/question-last with the spec's
/// rotation salt. Same inputs always render the same bytes.
#[must_use]
pub fn render_question(spec: &QuestionSpec, state: &str, question: &str) -> String {
    Question {
        spec,
        state,
        question,
    }
    .render()
}

/// Build the recall choice body from the pinned spec: one question with
/// positional keys over the candidate excerpts. Keys stay single-token
/// letter forms would break on (`first` not `1`); the served order is
/// the input order, so the bytes stay deterministic.
#[must_use]
pub fn choice_batch_body(
    settings: &Settings,
    state: &str,
    excerpts: &[String],
) -> Value {
    let spec = DecisionPoint::RecallRerank.spec(settings);
    debug_assert_eq!(spec.id, "recall.rerank");
    let keys: Vec<String> = spec.options();
    // Zip stops at the shorter side: at most one entry per spec label,
    // and empty excerpts yield no criteria (the server rejects those).
    let candidates: Vec<(String, String)> = keys
        .into_iter()
        .zip(excerpts.iter().cloned())
        .collect();
    let model = settings.models.decision.model.clone();
    super::client::choice_wire_body(&model, state, &candidates, &spec.prompt_template)
}

/// Build the recall wire body from the pinned spec. The spec owns the
/// words (instructions, labels, rung order); goldens prove the bytes.
/// Single schema home is `client::batch_body_with_instructions`; this
/// derives the spec values into it.
#[must_use]
pub fn recall_batch_body(settings: &Settings, state: &str, excerpts: &[String]) -> Value {
    let spec = DecisionPoint::RecallRelevance.spec(settings);
    recall_batch_body_for_spec(settings, &spec, state, excerpts)
}

/// Build the recall wire body for any pinned relevance spec.
#[must_use]
pub fn recall_batch_body_for_spec(
    settings: &Settings,
    spec: &QuestionSpec,
    state: &str,
    excerpts: &[String],
) -> Value {
    debug_assert_eq!(spec.id, "recall.relevance");
    let model = settings.models.decision.model.clone();
    super::client::batch_body_with_instructions(&model, state, excerpts, &spec.prompt_template)
}
