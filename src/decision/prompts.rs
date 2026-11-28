//! Single prompt renderer plus the recall wire-body compat shim.
//!
//! All prompt text flows through `render_question`. The recall shim
//! builds the legacy wire body from the pinned spec so the bytes stay
//! identical while the spec owns the words.

use fluent_llm::decision::{Question, QuestionSpec};
use serde_json::{Map, Value};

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

/// Even score rungs for N labels: N=3 reproduces the legacy 0/50/100.
fn score_for_rung(index: usize, count: usize) -> i64 {
    if count < 2 {
        return 0;
    }
    ((100 * index) / (count - 1)) as i64
}

/// Build the recall wire body from the pinned spec. The v1 spec carries
/// the legacy words (instructions, labels, rung order), so the bytes
/// match `batch_body` exactly; the golden proves it, not this comment.
#[must_use]
pub fn recall_batch_body(settings: &Settings, state: &str, excerpts: &[String]) -> Value {
    let spec = DecisionPoint::RecallRelevance.spec(settings);
    debug_assert_eq!(spec.id, "recall.relevance");
    debug_assert_eq!(spec.version, 1);
    let options = spec.options();
    let count = options.len().max(2);
    let mut questions = Map::new();
    for (i, text) in excerpts.iter().enumerate() {
        let criteria: Vec<Value> = options
            .iter()
            .enumerate()
            .map(|(rung, label)| {
                Value::Object(
                    [
                        (
                            "value".to_string(),
                            Value::Number(score_for_rung(rung, count).into()),
                        ),
                        ("label".to_string(), Value::String(label.clone())),
                    ]
                    .into_iter()
                    .collect(),
                )
            })
            .collect();
        questions.insert(
            format!("q{}", i + 1),
            Value::Object(
                [
                    ("type".to_string(), Value::String(spec.kind.clone())),
                    ("text".to_string(), Value::String(text.clone())),
                    ("criteria".to_string(), Value::Array(criteria)),
                    (
                        "instructions".to_string(),
                        Value::String(spec.prompt_template.clone()),
                    ),
                ]
                .into_iter()
                .collect(),
            ),
        );
    }
    // `model` names the configured judge, exactly as before.
    let model = settings
        .models
        .resolved(&settings.decision, &settings.semantic_search)
        .decision
        .model;
    Value::Object(
        [
            ("model".to_string(), Value::String(model)),
            ("state".to_string(), Value::String(state.to_string())),
            ("questions".to_string(), Value::Object(questions)),
        ]
        .into_iter()
        .collect(),
    )
}
