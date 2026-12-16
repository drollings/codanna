use codanna::decision::{
    batch_body, batch_body_with_instructions, choice_from_answer, choice_wire_body, decision_url,
    score_from_answer,
};
use serde_json::json;

#[test]
fn decision_wire_url_bare_host_gains_suffix() {
    assert_eq!(
        decision_url("http://127.0.0.1:8100"),
        "http://127.0.0.1:8100/v1/systemone"
    );
}

#[test]
fn decision_wire_url_v1_base_gains_systemone() {
    assert_eq!(
        decision_url("http://127.0.0.1:8100/v1"),
        "http://127.0.0.1:8100/v1/systemone"
    );
    assert_eq!(
        decision_url("http://127.0.0.1:8100/v1/"),
        "http://127.0.0.1:8100/v1/systemone"
    );
}

#[test]
fn decision_wire_url_suffixed_passthrough_and_cut() {
    assert_eq!(
        decision_url("http://127.0.0.1:8100/v1/systemone"),
        "http://127.0.0.1:8100/v1/systemone"
    );
    assert_eq!(
        decision_url("http://127.0.0.1:8100/v1/systemone?key=abc#frag"),
        "http://127.0.0.1:8100/v1/systemone"
    );
    assert_eq!(
        decision_url("https://example.com/v1/systemone/"),
        "https://example.com/v1/systemone"
    );
}

#[test]
fn decision_wire_url_short_input_no_panic() {
    let _ = decision_url("");
    let _ = decision_url("x");
    let _ = decision_url("http://");
}

#[test]
fn decision_wire_batch_body_shared_state_two_questions() {
    let body = batch_body(
        "decision",
        "how to parse json",
        &[
            "fn parse_json() {}".to_string(),
            "struct JsonError".to_string(),
        ],
    );
    assert_eq!(body["model"], json!("decision"));
    assert_eq!(body["state"], json!("how to parse json"));
    let q = body["questions"].as_object().expect("questions object");
    assert_eq!(q.len(), 2);
    for (i, key) in ["q1", "q2"].iter().enumerate() {
        let entry = &q[*key];
        assert_eq!(entry["type"], json!("score"));
        assert!(!entry["text"].as_str().unwrap().is_empty(), "{key} text");
        // The endpoint rejects questions without human instructions.
        assert!(
            entry["instructions"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "{key} instructions"
        );
        // Criteria pin the 0/50/100 contract both backends share.
        let crit = entry["criteria"].as_array().expect("criteria array");
        let values: Vec<i64> = crit.iter().map(|c| c["value"].as_i64().unwrap()).collect();
        assert_eq!(values, vec![0, 50, 100], "criteria values");
        let labels: Vec<&str> = crit.iter().map(|c| c["label"].as_str().unwrap()).collect();
        assert_eq!(labels, vec!["irrelevant", "partial", "relevant"]);
        let _ = i;
    }
}

#[test]
fn decision_wire_batch_body_states_not_merged() {
    // Differing states are two calls by contract, never one merged POST.
    let a = batch_body("decision", "state-a", &["excerpt-a".to_string()]);
    let b = batch_body("decision", "state-b", &["excerpt-b".to_string()]);
    assert_ne!(a["state"], b["state"]);
    assert!(a["questions"].as_object().unwrap().contains_key("q1"));
    assert!(b["questions"].as_object().unwrap().contains_key("q1"));
    assert_eq!(a["questions"].as_object().unwrap().len(), 1);
}

fn legend_answer() -> serde_json::Value {
    json!({
        "type": "score",
        "score": 2.0,
        "legend": {
            "0": {"value": 0, "label": "irrelevant"},
            "1": {"value": 50, "label": "partial"},
            "2": {"value": 100, "label": "relevant"}
        },
        "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
        "confidence": 0.7
    })
}

#[test]
fn decision_wire_answer_score_with_legend_ok() {
    let ans = legend_answer();
    let v = score_from_answer(&ans).expect("legend answer maps");
    assert_eq!(v.label, "relevant");
    assert!((v.confidence - 0.7).abs() < 1e-6);
    // Distribution ordered by mass; confidence is the top-1 mass.
    assert_eq!(v.distribution[0].0, "relevant");
    assert!((v.distribution[0].1 - 0.7).abs() < 1e-6);
    assert!((v.confidence - v.distribution[0].1).abs() < 1e-9);
    assert_eq!(v.distribution[2].0, "irrelevant");
}

#[test]
fn decision_wire_answer_score_shaped_legend_canonicalizes() {
    let ans = json!({
        "type": "score",
        "score": 2.0,
        "legend": {
            "0": {"score": 0.0},
            "1": {"score": 50.0},
            "2": {"score": 100.0}
        },
        "probabilities": {"0": 0.2, "1": 0.2, "2": 0.6},
        "confidence": 0.6
    });
    let v = score_from_answer(&ans).expect("score legend maps");
    assert_eq!(v.label, "relevant");
    assert_eq!(v.distribution[0].0, "relevant");
    let mut rest: Vec<&str> = v.distribution[1..]
        .iter()
        .map(|(l, _)| l.as_str())
        .collect();
    rest.sort_unstable();
    assert_eq!(rest, vec!["irrelevant", "partial"]);
}

#[test]
fn decision_wire_answer_missing_legend_is_fault() {
    let ans = json!({
        "type": "score",
        "score": 2.0,
        "probabilities": {"0": 0.3, "1": 0.5, "2": 0.2},
        "confidence": 0.5
    });
    let err = score_from_answer(&ans).expect_err("missing legend faults");
    assert!(err.to_string().contains("legend"), "names legend: {err}");
}

#[test]
fn decision_wire_answer_legend_gap_is_fault() {
    let mut ans = legend_answer();
    ans["legend"].as_object_mut().expect("legend").remove("2");
    let err = score_from_answer(&ans).expect_err("legend gap faults");
    assert!(err.to_string().contains("legend"), "names legend: {err}");
}

#[test]
fn decision_wire_answer_empty_distribution_faults() {
    let mut ans = legend_answer();
    *ans.get_mut("probabilities").expect("probs") = json!({});
    let err = score_from_answer(&ans).expect_err("empty dist faults");
    assert!(
        err.to_string().contains("distribution"),
        "names distribution: {err}"
    );
}

#[test]
fn decision_wire_answer_nonfinite_confidence_faults() {
    let mut ans = legend_answer();
    // serde_json cannot hold NaN; strings smuggle non-finite values instead.
    *ans.get_mut("confidence").expect("confidence") = json!("NaN");
    let err = score_from_answer(&ans).expect_err("non-finite confidence faults");
    assert!(
        err.to_string().contains("confidence"),
        "names confidence: {err}"
    );
}

#[test]
fn decision_wire_answer_unknown_type_faults() {
    let mut ans = legend_answer();
    *ans.get_mut("type").expect("type") = json!("mystery");
    let err = score_from_answer(&ans).expect_err("unknown type faults");
    assert!(err.to_string().contains("type"), "names type: {err}");
}

#[test]
fn decision_wire_batch_body_with_instructions_overrides_rubric() {
    let legacy = batch_body("decision", "s", &["e".to_string()]);
    let custom = batch_body_with_instructions("decision", "s", &["e".to_string()], "Rank it.");
    // Same schema, same criteria; the rubric words differ and the
    // excerpt rides in the model-visible instructions.
    assert_eq!(custom["model"], legacy["model"]);
    assert_eq!(custom["state"], legacy["state"]);
    assert_ne!(custom["questions"], legacy["questions"]);
    let rendered = custom["questions"]["q1"]["instructions"]
        .as_str()
        .expect("q1 instructions");
    assert!(rendered.starts_with("Rank it."), "rubric leads: {rendered}");
    assert!(
        rendered.ends_with("Excerpt:\ne"),
        "excerpt is model-visible: {rendered}"
    );
    assert_eq!(
        custom["questions"]["q1"]["criteria"],
        legacy["questions"]["q1"]["criteria"]
    );
}

#[test]
fn decision_wire_choice_body_single_question_positional_keys() {
    let body = choice_wire_body(
        "decision",
        "which candidate answers",
        &[
            ("first".to_string(), "excerpt one".to_string()),
            ("second".to_string(), "excerpt two".to_string()),
        ],
        "Pick the best.",
    );
    assert_eq!(body["model"], json!("decision"));
    assert_eq!(body["state"], json!("which candidate answers"));
    let q = body["questions"]["q1"].as_object().expect("q1 object");
    assert_eq!(q["type"], json!("choice"));
    assert_eq!(q["instructions"], json!("Pick the best."));
    let criteria = q["criteria"].as_object().expect("criteria object");
    assert_eq!(criteria["first"], json!("excerpt one"));
    assert_eq!(criteria["second"], json!("excerpt two"));
}

#[test]
fn decision_wire_choice_answer_maps_winner() {
    let ans = json!({
        "type": "choice",
        "choice": "second",
        "probabilities": {"first": 0.3, "second": 0.7},
        "confidence": 0.7,
    });
    let verdict = choice_from_answer(&ans).expect("choice decodes");
    assert_eq!(verdict.label, "second");
    assert!((verdict.confidence - 0.7).abs() < 1e-6);
    assert_eq!(verdict.distribution[0].0, "second");
}

#[test]
fn decision_wire_choice_answer_rejects_bad_shapes() {
    // Wrong kind.
    let err = choice_from_answer(&json!({"type": "score"})).expect_err("kind checked");
    assert!(err.to_string().contains("type"), "names type: {err}");
    // Winner outside the probability keys.
    let err = choice_from_answer(&json!({
        "type": "choice", "choice": "third", "probabilities": {"first": 0.5, "second": 0.5},
    }))
    .expect_err("unknown winner faults");
    assert!(err.to_string().contains("third"), "names key: {err}");
    // Empty distribution.
    let err =
        choice_from_answer(&json!({"type": "choice", "choice": "first", "probabilities": {}}))
            .expect_err("empty dist faults");
    assert!(
        err.to_string().contains("distribution"),
        "names distribution: {err}"
    );
    // Non-finite mass.
    let err = choice_from_answer(
        &json!({"type": "choice", "choice": "first", "probabilities": {"first": "NaN"}}),
    )
    .expect_err("non-finite mass faults");
    assert!(err.to_string().contains("mass"), "names mass: {err}");
}
