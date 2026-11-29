use codanna::config::{DecisionModelConfig, Settings};
use codanna::decision::decision_selection;

static DECISION_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn clear_decision_env() {
    for key in [
        "CI_MODELS__DECISION__ENABLED",
        "CI_MODELS__DECISION__BACKEND",
        "CI_MODELS__DECISION__BASE_URL",
        "CI_MODELS__DECISION__LOCAL_MODEL",
        "CI_MODELS__DECISION__MODEL",
        "CI_MODELS__DECISION__TIMEOUT_MS",
        "CI_MODELS__DECISION__MODE",
        "CI_MODELS__DECISION__THRESHOLD_ACT",
        "CI_MODELS__DECISION__THRESHOLD_REVIEW",
        "CI_MODELS__DECISION__MAX_CANDIDATES",
        "CI_MODELS__DECISION__MAX_EXCERPT_CHARS",
    ] {
        unsafe {
            std::env::remove_var(key);
        }
    }
}

fn enabled_remote() -> DecisionModelConfig {
    DecisionModelConfig {
        enabled: true,
        backend: "remote".to_string(),
        base_url: "http://127.0.0.1:8100".to_string(),
        local_model: String::new(),
        model: "decision".to_string(),
        timeout_ms: 2000,
        mode: "shadow".to_string(),
        threshold_act: 0.75,
        threshold_review: 0.45,
        max_candidates: 20,
        max_excerpt_chars: 2000,
    }
}

fn enabled_local() -> DecisionModelConfig {
    DecisionModelConfig {
        enabled: true,
        backend: "local".to_string(),
        base_url: String::new(),
        local_model: "models/decision/decoder_q4.onnx".to_string(),
        model: "decision".to_string(),
        timeout_ms: 2000,
        mode: "shadow".to_string(),
        threshold_act: 0.75,
        threshold_review: 0.45,
        max_candidates: 20,
        max_excerpt_chars: 2000,
    }
}

fn settings_with_decision(
    backend: &str,
    base_url: &str,
    local_model: &str,
) -> Settings {
    let mut settings = Settings::default();
    settings.models.decision.enabled = true;
    settings.models.decision.backend = backend.to_string();
    settings.models.decision.base_url = base_url.to_string();
    settings.models.decision.local_model = local_model.to_string();
    settings
}

#[test]
fn decision_config_defaults_disabled() {
    let cfg = DecisionModelConfig::default();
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
    assert!(!settings.models.decision.enabled);
    assert!(settings.validate().is_ok());
}

#[test]
fn decision_config_validation_remote_blank_base_names_field() {
    let mut cfg = enabled_remote();
    cfg.base_url = String::new();
    let err = cfg.validate().expect_err("blank base must fail for remote");
    assert!(err.contains("base_url"), "must name base_url: {err}");
}

#[test]
fn decision_config_validation_local_blank_model_names_field() {
    let mut cfg = enabled_local();
    cfg.local_model = String::new();
    let err = cfg.validate().expect_err("blank local must fail for local");
    assert!(
        err.contains("local_model"),
        "must name local_model: {err}"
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
    let both = settings_with_decision(
        "auto",
        "http://127.0.0.1:8100",
        "models/decision/decoder_q4.onnx",
    );
    assert_eq!(decision_selection(&both), Some("local"));
    let remote_only = settings_with_decision("auto", "http://127.0.0.1:8100", "");
    assert_eq!(decision_selection(&remote_only), Some("remote"));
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
        std::env::set_var("CI_MODELS__DECISION__ENABLED", "true");
        std::env::set_var("CI_MODELS__DECISION__BACKEND", "auto");
        std::env::set_var(
            "CI_MODELS__DECISION__BASE_URL",
            "http://127.0.0.1:8100",
        );
        std::env::set_var(
            "CI_MODELS__DECISION__LOCAL_MODEL",
            "models/decision/decoder_q4.onnx",
        );
        std::env::set_var("CI_MODELS__DECISION__MODEL", "decision");
        std::env::set_var("CI_MODELS__DECISION__TIMEOUT_MS", "1500");
        std::env::set_var("CI_MODELS__DECISION__MODE", "shadow");
        std::env::set_var("CI_MODELS__DECISION__THRESHOLD_ACT", "0.8");
        std::env::set_var("CI_MODELS__DECISION__THRESHOLD_REVIEW", "0.5");
        std::env::set_var("CI_MODELS__DECISION__MAX_CANDIDATES", "7");
        std::env::set_var("CI_MODELS__DECISION__MAX_EXCERPT_CHARS", "500");
    }
    let settings = Settings::load_from(&path).expect("env layered load");
    unsafe {
        for key in [
            "CI_MODELS__DECISION__ENABLED",
            "CI_MODELS__DECISION__BACKEND",
            "CI_MODELS__DECISION__BASE_URL",
            "CI_MODELS__DECISION__LOCAL_MODEL",
            "CI_MODELS__DECISION__MODEL",
            "CI_MODELS__DECISION__TIMEOUT_MS",
            "CI_MODELS__DECISION__MODE",
            "CI_MODELS__DECISION__THRESHOLD_ACT",
            "CI_MODELS__DECISION__THRESHOLD_REVIEW",
            "CI_MODELS__DECISION__MAX_CANDIDATES",
            "CI_MODELS__DECISION__MAX_EXCERPT_CHARS",
        ] {
            std::env::remove_var(key);
        }
    }
    assert!(settings.models.decision.enabled);
    assert_eq!(settings.models.decision.backend, "auto");
    assert_eq!(
        settings.models.decision.base_url,
        "http://127.0.0.1:8100"
    );
    assert_eq!(
        settings.models.decision.local_model,
        "models/decision/decoder_q4.onnx"
    );
    assert_eq!(settings.models.decision.mode, "shadow");
    assert_eq!(settings.models.decision.timeout_ms, 1500);
    assert!((settings.models.decision.threshold_act - 0.8).abs() < 1e-6);
    assert!((settings.models.decision.threshold_review - 0.5).abs() < 1e-6);
    assert_eq!(settings.models.decision.max_candidates, 7);
    assert_eq!(settings.models.decision.max_excerpt_chars, 500);
    assert!(settings.models.decision.validate().is_ok());
}

#[test]
fn decision_config_serialization_round_trip_tolerates_unknown_fields() {
    let _guard = DECISION_ENV_LOCK.lock().expect("env lock");
    clear_decision_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("settings.toml");
    let toml_text = r#"
version = 1
[models.decision]
enabled = false
backend = "auto"
base_url = ""
local_model = ""
model = "decision"
timeout_ms = 2000
mode = "shadow"
threshold_act = 0.75
threshold_review = 0.45
max_candidates = 20
max_excerpt_chars = 2000
future_unknown_field = "tolerated"
"#;
    std::fs::write(&path, toml_text).expect("write config");
    let settings = Settings::load_from(&path).expect("unknown fields tolerated");
    assert!(!settings.models.decision.enabled);
    let round = toml::to_string_pretty(&settings).expect("serialize");
    let back: Settings = toml::from_str(&round).expect("round trip");
    assert_eq!(back.models.decision.model, "decision");
    assert_eq!(back.models.decision.max_candidates, 20);
}

#[test]
fn decision_config_legacy_table_is_ignored() {
    // No backward compatibility: a stale [decision] table loads (unknown
    // tables are tolerated) but changes nothing — the gate stays off
    // until [models.decision] is configured.
    let _guard = DECISION_ENV_LOCK.lock().expect("env lock");
    clear_decision_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("settings.toml");
    let toml_text = r#"
version = 1
[decision]
enabled = true
base_url = "http://127.0.0.1:8100"
model = "decision"
"#;
    std::fs::write(&path, toml_text).expect("write config");
    let settings = Settings::load_from(&path).expect("legacy table tolerated");
    assert!(!settings.models.decision.enabled);
    assert!(!settings.models.decision.is_active());
}
