use codanna::config::{DecisionConfig, Settings};

static DECISION_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn clear_decision_env() {
    for key in [
        "CI_DECISION__ENABLED",
        "CI_DECISION__BACKEND",
        "CI_DECISION__BASE_URL",
        "CI_DECISION__LOCAL_MODEL",
        "CI_DECISION__MODEL",
        "CI_DECISION__TIMEOUT_MS",
        "CI_DECISION__MODE",
        "CI_DECISION__THRESHOLD_ACT",
        "CI_DECISION__THRESHOLD_REVIEW",
        "CI_DECISION__MAX_CANDIDATES",
        "CI_DECISION__MAX_EXCERPT_CHARS",
    ] {
        unsafe {
            std::env::remove_var(key);
        }
    }
}

fn enabled_remote() -> DecisionConfig {
    DecisionConfig {
        enabled: true,
        backend: "remote".to_string(),
        base_url: "http://127.0.0.1:8100".to_string(),
        local_model: String::new(),
        model: "decision".to_string(),
        timeout_ms: 2000,
        mode: "enforce".to_string(),
        threshold_act: 0.75,
        threshold_review: 0.45,
        max_candidates: 20,
        max_excerpt_chars: 2000,
    }
}

fn enabled_local() -> DecisionConfig {
    DecisionConfig {
        enabled: true,
        backend: "local".to_string(),
        base_url: String::new(),
        local_model: "models/decision/decoder_q4.onnx".to_string(),
        model: "decision".to_string(),
        timeout_ms: 2000,
        mode: "enforce".to_string(),
        threshold_act: 0.75,
        threshold_review: 0.45,
        max_candidates: 20,
        max_excerpt_chars: 2000,
    }
}

#[test]
fn decision_config_defaults_disabled() {
    let cfg = DecisionConfig::default();
    assert!(!cfg.enabled);
    assert_eq!(cfg.backend, "auto");
    assert!(cfg.base_url.is_empty());
    assert!(cfg.local_model.is_empty());
    assert_eq!(cfg.model, "decision");
    assert_eq!(cfg.timeout_ms, 2000);
    assert_eq!(cfg.mode, "shadow");
    assert!((cfg.threshold_act - 0.75).abs() < f32::EPSILON);
    assert!((cfg.threshold_review - 0.45).abs() < f32::EPSILON);
    assert_eq!(cfg.max_candidates, 20);
    assert_eq!(cfg.max_excerpt_chars, 2000);
    assert!(cfg.validate().is_ok());

    let settings = Settings::default();
    assert!(!settings.decision.enabled);
    assert!(settings.validate().is_ok());
}

#[test]
fn decision_config_validation_remote_blank_base_names_field() {
    let mut cfg = enabled_remote();
    cfg.base_url = String::new();
    let err = cfg.validate().expect_err("blank base must fail for remote");
    assert!(err.contains("base_url"), "error must name base_url: {err}");
}

#[test]
fn decision_config_validation_local_blank_model_names_field() {
    let mut cfg = enabled_local();
    cfg.local_model = String::new();
    let err = cfg.validate().expect_err("blank local must fail for local");
    assert!(
        err.contains("local_model"),
        "error must name local_model: {err}"
    );
}

#[test]
fn decision_config_validation_auto_blank_pair_names_both() {
    let mut cfg = enabled_remote();
    cfg.backend = "auto".to_string();
    cfg.base_url = String::new();
    cfg.local_model = String::new();
    let err = cfg.validate().expect_err("auto with neither must fail");
    assert!(err.contains("base_url"), "must name base_url: {err}");
    assert!(err.contains("local_model"), "must name local_model: {err}");
}

#[test]
fn decision_config_validation_auto_prefers_local() {
    let mut cfg = enabled_remote();
    cfg.backend = "auto".to_string();
    cfg.local_model = "models/decision/decoder_q4.onnx".to_string();
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.selected_backend(), Some("local"));
    cfg.local_model = String::new();
    assert_eq!(cfg.selected_backend(), Some("remote"));
}

#[test]
fn decision_config_validation_bad_backend_spelling_names_field() {
    let mut cfg = enabled_remote();
    cfg.backend = "sometimes".to_string();
    let err = cfg.validate().expect_err("bad backend must fail");
    assert!(err.contains("backend"), "must name backend: {err}");
}

#[test]
fn decision_config_validation_bad_threshold_order_names_pair() {
    let mut cfg = enabled_remote();
    cfg.threshold_act = 0.4;
    cfg.threshold_review = 0.6;
    let err = cfg.validate().expect_err("bad order must fail");
    assert!(err.contains("threshold_act"), "must name act: {err}");
    assert!(err.contains("threshold_review"), "must name review: {err}");
}

#[test]
fn decision_config_validation_non_loopback_http_fails() {
    let mut cfg = enabled_remote();
    cfg.base_url = "http://example.com:8100".to_string();
    let err = cfg.validate().expect_err("non-loopback http must fail");
    assert!(err.contains("base_url"), "must name base_url: {err}");
}

#[test]
fn decision_config_validation_https_private_ip_fails() {
    let mut cfg = enabled_remote();
    cfg.base_url = "https://192.168.1.10:8100".to_string();
    let err = cfg.validate().expect_err("https private IP must fail");
    assert!(err.contains("base_url"), "must name base_url: {err}");
}

#[test]
fn decision_config_validation_accepts_loopback_and_public_https() {
    let mut cfg = enabled_remote();
    cfg.base_url = "http://localhost:8100".to_string();
    assert!(cfg.validate().is_ok());
    cfg.base_url = "http://127.0.0.1:8100".to_string();
    assert!(cfg.validate().is_ok());
    cfg.base_url = "https://example.com".to_string();
    assert!(cfg.validate().is_ok());
}

#[test]
fn decision_config_env_overrides_pin() {
    let _guard = DECISION_ENV_LOCK.lock().expect("env lock");
    clear_decision_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("settings.toml");
    std::fs::write(&path, "version = 1\n").expect("write minimal config");

    unsafe {
        std::env::set_var("CI_DECISION__ENABLED", "true");
        std::env::set_var("CI_DECISION__BACKEND", "auto");
        std::env::set_var("CI_DECISION__BASE_URL", "http://127.0.0.1:8100");
        std::env::set_var("CI_DECISION__LOCAL_MODEL", "models/decision/decoder_q4.onnx");
        std::env::set_var("CI_DECISION__MODEL", "decision");
        std::env::set_var("CI_DECISION__TIMEOUT_MS", "1500");
        std::env::set_var("CI_DECISION__MODE", "shadow");
        std::env::set_var("CI_DECISION__THRESHOLD_ACT", "0.8");
        std::env::set_var("CI_DECISION__THRESHOLD_REVIEW", "0.5");
        std::env::set_var("CI_DECISION__MAX_CANDIDATES", "7");
        std::env::set_var("CI_DECISION__MAX_EXCERPT_CHARS", "500");
    }
    let settings = Settings::load_from(&path).expect("env layered load");
    unsafe {
        for key in [
            "CI_DECISION__ENABLED",
            "CI_DECISION__BACKEND",
            "CI_DECISION__BASE_URL",
            "CI_DECISION__LOCAL_MODEL",
            "CI_DECISION__MODEL",
            "CI_DECISION__TIMEOUT_MS",
            "CI_DECISION__MODE",
            "CI_DECISION__THRESHOLD_ACT",
            "CI_DECISION__THRESHOLD_REVIEW",
            "CI_DECISION__MAX_CANDIDATES",
            "CI_DECISION__MAX_EXCERPT_CHARS",
        ] {
            std::env::remove_var(key);
        }
    }
    assert!(settings.decision.enabled);
    assert_eq!(settings.decision.backend, "auto");
    assert_eq!(settings.decision.base_url, "http://127.0.0.1:8100");
    assert_eq!(
        settings.decision.local_model,
        "models/decision/decoder_q4.onnx"
    );
    assert_eq!(settings.decision.mode, "shadow");
    assert_eq!(settings.decision.timeout_ms, 1500);
    assert!((settings.decision.threshold_act - 0.8).abs() < 1e-6);
    assert!((settings.decision.threshold_review - 0.5).abs() < 1e-6);
    assert_eq!(settings.decision.max_candidates, 7);
    assert_eq!(settings.decision.max_excerpt_chars, 500);
    assert!(settings.decision.validate().is_ok());
}

#[test]
fn decision_config_serialization_round_trip_tolerates_unknown_fields() {
    let _guard = DECISION_ENV_LOCK.lock().expect("env lock");
    clear_decision_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("settings.toml");
    let toml_text = r#"
version = 1
[decision]
enabled = false
backend = "auto"
base_url = ""
local_model = ""
model = "decision"
timeout_ms = 2000
mode = "enforce"
threshold_act = 0.75
threshold_review = 0.45
max_candidates = 20
max_excerpt_chars = 2000
future_unknown_field = "tolerated"
"#;
    std::fs::write(&path, toml_text).expect("write config");
    let settings = Settings::load_from(&path).expect("unknown fields tolerated");
    assert!(!settings.decision.enabled);
    let round = toml::to_string_pretty(&settings).expect("serialize");
    let back: Settings = toml::from_str(&round).expect("round trip");
    assert_eq!(back.decision.model, "decision");
    assert_eq!(back.decision.max_candidates, 20);
}
