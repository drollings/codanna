use codanna::config::{RecallConfig, Settings};
use codanna::query::{Intent, STEER_THRESHOLD, classify, load_goldens, significant_terms};

static RECALL_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn clear_recall_env() {
    for key in [
        "CI_RECALL__ENABLED",
        "CI_RECALL__MODE",
        "CI_RECALL__INTENT",
        "CI_RECALL__LADDER",
        "CI_RECALL__GATE",
        "CI_RECALL__STEER_THRESHOLD",
        "CI_RECALL__VECTOR_MARGIN",
        "CI_RECALL__MAX_CANDIDATES",
    ] {
        unsafe {
            std::env::remove_var(key);
        }
    }
}

fn expected_intent(name: &str) -> Intent {
    match name {
        "exact" => Intent::Exact,
        "definition" => Intent::Definition,
        "caller_seeking" => Intent::CallerSeeking,
        "conceptual" => Intent::Conceptual,
        "orientation" => Intent::Orientation,
        _ => Intent::Unknown,
    }
}

#[test]
fn decision_intent_defaults_participate_enforce() {
    let cfg = RecallConfig::default();
    assert!(cfg.enabled);
    // Enforce is the shipped default; drops stay unwired inside it.
    assert_eq!(cfg.mode, "enforce");
    assert!(cfg.intent && cfg.ladder && cfg.gate);
    assert!((cfg.steer_threshold - 0.7).abs() < f32::EPSILON);
    assert!((cfg.vector_margin - 0.2).abs() < f32::EPSILON);
    assert_eq!(cfg.max_candidates, 20);
    assert!(cfg.validate().is_ok());
    assert!(cfg.is_active() && cfg.is_enforce());
    assert_eq!(STEER_THRESHOLD, 0.7);

    let settings = Settings::default();
    assert!(settings.recall.enabled);
    assert!(settings.validate().is_ok());
}

#[test]
fn decision_intent_battery_matches_frozen_goldens() {
    let goldens = load_goldens().expect("goldens parse");
    let mut misses = Vec::new();
    for pair in &goldens.pairs {
        let verdict = classify(&pair.query);
        if verdict.intent != expected_intent(&pair.expected_intent) {
            misses.push(format!("{}: got {:?}", pair.id, verdict.intent));
        }
    }
    assert!(misses.is_empty(), "intent battery misses: {misses:?}");
}

#[test]
fn decision_intent_unknown_fallback_never_guesses() {
    for query in [
        "flibbertigibbet wobble quark",
        "the and of",
        "",
        "   ",
        "xyzzy plugh",
    ] {
        let verdict = classify(query);
        assert_eq!(
            verdict.intent,
            Intent::Unknown,
            "unprobed phrasing falls through: {query:?}"
        );
        assert_eq!(verdict.confidence, 0.0);
    }
}

#[test]
fn decision_intent_exact_paths_resolve() {
    let verdict = classify("symbol_id:101");
    assert_eq!(verdict.intent, Intent::Exact);
    assert_eq!(verdict.confidence, 1.0);
    let single = classify("authenticate_user");
    assert_eq!(single.intent, Intent::Definition);
    let caller = classify("who calls authenticate_user");
    assert_eq!(caller.intent, Intent::CallerSeeking);
    assert!(caller.subject.contains(&"authenticate_user".to_string()));
    assert!(!caller.subject.iter().any(|t| t == "calls" || t == "who"));
}

#[test]
fn decision_intent_vocabulary_pins() {
    assert_eq!(
        codanna::query::split_camel_token("createWriterWithRetry"),
        vec!["create", "Writer", "With", "Retry"]
    );
    assert_eq!(
        codanna::query::split_camel_token("HTTPServer"),
        vec!["HTTP", "Server"]
    );
    assert!(codanna::query::is_filler("the"));
    assert!(!codanna::query::is_filler("parse"));
    let terms = significant_terms("Where does the AuthenticateUser live?");
    assert!(terms.contains(&"authenticateuser".to_string()) || terms.contains(&"authenticate".to_string()));
    assert!(!terms.iter().any(|t| t == "the" || t == "where" || t == "does"));
}

#[test]
fn decision_intent_env_overrides_pin() {
    let _guard = RECALL_ENV_LOCK.lock().expect("env lock");
    clear_recall_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("settings.toml");
    std::fs::write(&path, "version = 1\n").expect("write minimal config");
    unsafe {
        std::env::set_var("CI_RECALL__ENABLED", "true");
        std::env::set_var("CI_RECALL__MODE", "enforce");
        std::env::set_var("CI_RECALL__STEER_THRESHOLD", "0.8");
        std::env::set_var("CI_RECALL__VECTOR_MARGIN", "0.15");
        std::env::set_var("CI_RECALL__MAX_CANDIDATES", "7");
    }
    let settings = Settings::load_from(&path).expect("env layered load");
    clear_recall_env();
    assert!(settings.recall.enabled);
    assert_eq!(settings.recall.mode, "enforce");
    assert!((settings.recall.steer_threshold - 0.8).abs() < 1e-6);
    assert!((settings.recall.vector_margin - 0.15).abs() < 1e-6);
    assert_eq!(settings.recall.max_candidates, 7);
    assert!(settings.recall.validate().is_ok());
}

#[test]
fn decision_intent_validation_names_fields() {
    let bad_mode = RecallConfig {
        mode: "sometimes".to_string(),
        ..Default::default()
    };
    let err = bad_mode.validate().expect_err("bad mode must fail");
    assert!(err.contains("mode"), "names mode: {err}");
    let bad_threshold = RecallConfig {
        steer_threshold: 1.5,
        ..Default::default()
    };
    let err = bad_threshold.validate().expect_err("bad threshold must fail");
    assert!(err.contains("steer_threshold"), "names threshold: {err}");
    let nan_cfg = RecallConfig {
        vector_margin: f32::NAN,
        ..Default::default()
    };
    assert!(nan_cfg.validate().is_err());
    let off = RecallConfig {
        enabled: false,
        mode: "bogus".to_string(),
        ..Default::default()
    };
    assert!(off.validate().is_ok(), "disabled stays inert");
}

#[test]
fn decision_intent_shadow_serves_bytes_unchanged() {
    let dir = tempfile::tempdir().expect("tempdir");
    let make = |recall: RecallConfig| {
        let settings = Settings {
            index_path: dir.path().join("index"),
            workspace_root: None,
            recall,
            ..Default::default()
        };
        codanna::indexing::facade::IndexFacade::new(std::sync::Arc::new(settings))
            .expect("facade builds")
    };
    let on = make(RecallConfig::default());
    let off = make(RecallConfig {
        enabled: false,
        ..Default::default()
    });
    let a = on.search("authenticate", 5, None, None, None);
    let b = off.search("authenticate", 5, None, None, None);
    assert_eq!(
        format!("{a:?}"),
        format!("{b:?}"),
        "shadow changes no served bytes"
    );
}

#[test]
fn decision_intent_orientation_outranks_generic_definition_phrasing() {
    // "what is" is the weakest signal: topic words route to the card plane.
    for query in [
        "who owns this project and what is the layout",
        "what is the layout",
        "where does authentication live",
    ] {
        let verdict = classify(query);
        assert_eq!(verdict.intent, Intent::Orientation, "card plane: {query}");
    }
}

#[test]
fn decision_intent_single_identifier_stays_definition() {
    // A lone token names a symbol even when it reads like a topic word.
    for query in ["layout_manager", "owner", "authenticate_user"] {
        let verdict = classify(query);
        assert_eq!(verdict.intent, Intent::Definition, "symbol lookup: {query}");
    }
}

#[test]
fn decision_intent_steering_target_extracts_name() {
    use codanna::query::steering_target;
    assert_eq!(
        steering_target("who calls authenticate_user"),
        Some("authenticate_user".to_string())
    );
    assert_eq!(
        steering_target("what is load_from"),
        Some("load_from".to_string())
    );
    assert_eq!(steering_target("symbol_id:42"), None);
    // Intent-agnostic extraction: the caller only steers caller/definition intents.
    assert_eq!(steering_target("how does login work"), Some("login".to_string()));
    assert_eq!(steering_target(""), None);
    assert_eq!(steering_target("who calls"), None);
}

#[test]
fn decision_intent_steering_target_skips_articles_and_demonstratives() {
    use codanna::query::steering_target;
    assert_eq!(
        steering_target("what is the parser"),
        Some("parser".to_string())
    );
    assert_eq!(
        steering_target("what is this project about"),
        Some("project".to_string())
    );
}

#[test]
fn decision_intent_this_project_orients_to_card() {
    for query in ["what is this project about", "what does this project do?"] {
        assert_eq!(
            classify(query).intent,
            Intent::Orientation,
            "card plane: {query}"
        );
    }
}
