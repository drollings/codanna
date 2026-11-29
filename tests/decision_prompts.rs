//! Prompt goldens: pinned specs render byte-identical prompts, and the
//! recall shim carries each excerpt in the model-visible instructions.

use codanna::config::Settings;
use codanna::decision::{
    DecisionPoint, batch_body, recall_batch_body, render_question,
};
use sha2::{Digest, Sha256};

const GOLDENS: &str = include_str!("../src/decision/prompt_goldens.json");

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn point_for(id: &str) -> DecisionPoint {
    match id {
        "recall.relevance" => DecisionPoint::RecallRelevance,
        "recall.rerank" => DecisionPoint::RecallRerank,
        "triage.class" => DecisionPoint::TriageClass,
        "steer.disambiguate" => DecisionPoint::SteerDisambiguate,
        other => panic!("unknown golden point {other:?}"),
    }
}

#[test]
fn rendered_prompts_match_goldens_byte_identical() {
    let settings = Settings::default();
    let golden: serde_json::Value = serde_json::from_str(GOLDENS).unwrap();
    assert_eq!(golden["version"], 1);
    let cases = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4, "one golden per point");
    for case in cases {
        let point = point_for(case["point"].as_str().unwrap());
        let spec = point.spec(&settings);
        assert_eq!(spec.version, case["spec_version"].as_u64().unwrap());
        assert!(spec.validate().is_ok());
        let rendered = render_question(
            &spec,
            case["state"].as_str().unwrap(),
            case["question"].as_str().unwrap(),
        );
        assert_eq!(rendered, case["rendered"].as_str().unwrap());
        assert_eq!(sha(rendered.as_bytes()), case["sha256"].as_str().unwrap());
    }
}

#[test]
fn recall_shim_carries_excerpts_in_instructions() {
    let settings = Settings::default();
    let golden: serde_json::Value = serde_json::from_str(GOLDENS).unwrap();
    let compat = &golden["compat"];
    let excerpts: Vec<String> = compat["excerpts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let state = compat["state"].as_str().unwrap();
    let model = compat["model"].as_str().unwrap();
    let shim = recall_batch_body(&settings, state, &excerpts);
    let legacy = batch_body(model, state, &excerpts);
    // Same envelope and criteria contract as the frozen legacy body;
    // the shim additionally surfaces each excerpt in the model-visible
    // instructions (gateways score what instructions name).
    assert_eq!(shim["model"], legacy["model"]);
    assert_eq!(shim["state"], legacy["state"]);
    let shim_questions = shim["questions"].as_object().unwrap();
    assert_eq!(shim_questions.len(), excerpts.len());
    for (index, excerpt) in excerpts.iter().enumerate() {
        let key = format!("q{}", index + 1);
        let entry = &shim_questions[key.as_str()];
        assert_eq!(entry["type"], serde_json::json!("score"));
        assert_eq!(entry["text"], serde_json::json!(excerpt));
        let rendered = entry["instructions"].as_str().expect("q instructions");
        assert!(
            rendered.ends_with(&format!("Excerpt:\n{excerpt}")),
            "excerpt model-visible: {rendered}"
        );
        assert_eq!(
            entry["criteria"], legacy["questions"][key.as_str()]["criteria"]
        );
    }
    let shim_bytes = serde_json::to_string(&shim).unwrap();
    assert_eq!(sha(shim_bytes.as_bytes()), compat["sha256"].as_str().unwrap());
}

#[test]
fn recall_choice_matches_pinned_wire_bytes() {
    use codanna::decision::choice_batch_body;
    let settings = Settings::default();
    let golden: serde_json::Value = serde_json::from_str(GOLDENS).unwrap();
    let compat = &golden["choice_compat"];
    let excerpts: Vec<String> = compat["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["excerpt"].as_str().unwrap().to_string())
        .collect();
    let shim = choice_batch_body(&settings, compat["state"].as_str().unwrap(), &excerpts);
    let shim_bytes = serde_json::to_string(&shim).unwrap();
    assert_eq!(sha(shim_bytes.as_bytes()), compat["sha256"].as_str().unwrap());
    // Positional keys in served order; the template owns the words.
    let questions = shim["questions"]["q1"].as_object().unwrap();
    assert_eq!(questions["type"], serde_json::json!("choice"));
    let criteria = questions["criteria"].as_object().unwrap();
    assert_eq!(criteria.len(), excerpts.len());
    assert_eq!(criteria["first"], serde_json::json!("pub struct Ladder"));
}

#[test]
fn registry_specs_validate_and_carry_point_thresholds() {
    let settings = Settings::default();
    for point in DecisionPoint::all() {
        let spec = point.spec(&settings);
        assert!(spec.validate().is_ok(), "{:?} spec validates", point.id());
        assert_eq!(spec.version, 1);
        let pair = settings.models.points.get(point.config_key()).unwrap();
        assert!((spec.act_threshold - f64::from(pair.act)).abs() < 1e-9);
        assert!((spec.review_threshold - f64::from(pair.review)).abs() < 1e-9);
    }
    // A custom per-point pair flows into its spec only.
    let mut custom = Settings::default();
    let pair = custom.models.points.get_mut("triage_class").unwrap();
    pair.act = 0.9;
    pair.review = 0.8;
    let triage = DecisionPoint::TriageClass.spec(&custom);
    let want = f64::from(custom.models.points.get("triage_class").unwrap().act);
    assert!((triage.act_threshold - want).abs() < 1e-12);
    let recall = DecisionPoint::RecallRelevance.spec(&custom);
    assert!((recall.act_threshold - 0.75).abs() < f64::from(f32::EPSILON));
}

#[test]
fn spec_validation_rejects_bad_shapes() {
    use fluent_llm::decision::QuestionSpec;
    let good = DecisionPoint::RecallRelevance.spec(&Settings::default());
    let bad_kind = QuestionSpec::new()
        .id("x".to_string())
        .version(1)
        .kind("poem".to_string())
        .prompt_template("t".to_string())
        .options_csv("a,b".to_string())
        .act_threshold(0.9)
        .review_threshold(0.7)
        .timeout_ms(1000)
        .cacheable(false)
        .build();
    assert!(bad_kind.validate().is_err());
    let bad_label = QuestionSpec::new()
        .id("x".to_string())
        .version(1)
        .kind("choice".to_string())
        .prompt_template("t".to_string())
        .options_csv("has space,b".to_string())
        .act_threshold(0.9)
        .review_threshold(0.7)
        .timeout_ms(1000)
        .cacheable(false)
        .build();
    assert!(bad_label.validate().is_err());
    // Rotation outside the closed set refuses at spec build validation.
    let bad_rotation = QuestionSpec::new()
        .id(good.id.clone())
        .version(good.version)
        .kind(good.kind.clone())
        .prompt_template(good.prompt_template.clone())
        .options_csv(good.options_csv.clone())
        .act_threshold(good.act_threshold)
        .review_threshold(good.review_threshold)
        .timeout_ms(good.timeout_ms)
        .cacheable(good.cacheable)
        .rotation("whirl".to_string())
        .build();
    assert!(bad_rotation.validate().is_err());
}

#[test]
fn rotation_is_stable_per_question_and_spreads_across_questions() {
    let settings = Settings::default();
    let spec = DecisionPoint::SteerDisambiguate.spec(&settings);
    let a = render_question(&spec, "Widget", "1. A at f.rs:1\n2. B at g.rs:2");
    assert_eq!(a, render_question(&spec, "Widget", "1. A at f.rs:1\n2. B at g.rs:2"));
    let b = render_question(&spec, "Widget", "1. C at h.rs:3\n2. D at i.rs:4");
    assert_ne!(a, b, "rotation must spread option order across questions");
    // The unrotated anchor never spreads.
    let anchor = DecisionPoint::RecallRelevance.spec(&settings);
    let r1 = render_question(&anchor, "s", "q1");
    let r2 = render_question(&anchor, "s", "q2");
    assert!(r1.contains("Options: irrelevant,partial,relevant"));
    assert!(r2.contains("Options: irrelevant,partial,relevant"));
}

#[test]
fn rendered_v2_prompts_match_goldens_byte_identical() {
    let settings = Settings::default();
    let golden: serde_json::Value = serde_json::from_str(GOLDENS).unwrap();
    assert_eq!(golden["version"], 1);
    let spec = DecisionPoint::relevance_spec_v2(&settings);
    assert_eq!(spec.id, "recall.relevance");
    assert_eq!(spec.version, 2);
    assert!(spec.validate().is_ok());
    // v1 stays generic: the conditioned criteria live only in v2.
    let v1 = DecisionPoint::RecallRelevance.spec(&settings);
    assert_eq!(v1.version, 1);
    assert!(!v1.prompt_template.contains("caller-seeking"));
    assert!(spec.prompt_template.contains("caller-seeking"));
    assert!(spec.prompt_template.contains("definition:"));
    let cases = golden["v2_cases"].as_array().expect("v2 goldens pinned");
    assert_eq!(cases.len(), 2, "one golden per exercised intent branch");
    for case in cases {
        let state = DecisionPoint::relevance_state_v2(
            case["intent"].as_str().unwrap(),
            case["question"].as_str().unwrap(),
        );
        assert_eq!(state, case["state"].as_str().unwrap());
        let rendered = render_question(&spec, &state, case["question"].as_str().unwrap());
        assert_eq!(rendered, case["rendered"].as_str().unwrap());
        assert_eq!(sha(rendered.as_bytes()), case["sha256"].as_str().unwrap());
    }
}
