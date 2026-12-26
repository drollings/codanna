//! `[models]` table pins: validation, aliases, env, byte-identity.

use codanna::config::{ModelsConfig, Settings};
use std::sync::{Mutex, MutexGuard};

static SERIAL: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn write_tmp(content: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("settings.toml");
    std::fs::write(&path, content).unwrap();
    (dir, path)
}

#[test]
fn models_defaults_preserve_current_behavior() {
    let _g = lock();
    let models = ModelsConfig::default();
    assert!(!models.chat.enabled);
    assert!(!models.decision.enabled);
    assert!(!models.embedding.enabled);
    assert!(models.embedding.base_url.is_empty());
    for name in ["recall_relevance", "triage_class", "steer_disambiguate"] {
        let pair = models.points.get(name).expect("point default");
        assert!((pair.act - 0.75).abs() < f32::EPSILON, "{name} act");
        assert!((pair.review - 0.45).abs() < f32::EPSILON, "{name} review");
    }
    assert!(Settings::default().validate().is_ok());
    // Specific judge-decision gates default off: earned authority alone
    // never grants a blanket label transfer.
    assert!(!models.decision_gates.demote);
    assert!(!models.decision_gates.suppress);
    assert!(!models.decision_gates.choice);
}

#[test]
fn models_endpoint_validation_pins() {
    let _g = lock();
    let mut models = ModelsConfig::default();
    // Disabled records stay inert whatever they carry.
    models.decision.base_url = "not a url".to_string();
    assert!(models.validate().is_ok());

    // Enabled loopback and https pass.
    models.decision.enabled = true;
    models.decision.model = "decision".to_string();
    models.decision.base_url = "http://127.0.0.1:8100".to_string();
    assert!(models.validate().is_ok());
    models.decision.base_url = "https://judge.example.com".to_string();
    assert!(models.validate().is_ok());

    // Plaintext LAN refuses fail-closed when enabled.
    models.decision.base_url = "http://192.168.1.10:8100".to_string();
    let err = models.validate().expect_err("LAN plaintext must refuse");
    assert!(err.contains("base_url"), "must name base_url: {err}");

    // Blank base or model refuses when enabled.
    models.decision.base_url = String::new();
    let err = models.validate().expect_err("blank base must refuse");
    assert!(err.contains("base_url"), "must name base_url: {err}");
    models.decision.base_url = "http://127.0.0.1:8100".to_string();
    models.decision.model = String::new();
    let err = models.validate().expect_err("blank model must refuse");
    assert!(err.contains("model"), "must name model: {err}");
    models.decision.model = "decision".to_string();

    // Zero timeout refuses when enabled.
    models.decision.timeout_ms = 0;
    let err = models.validate().expect_err("zero timeout must refuse");
    assert!(err.contains("timeout_ms"), "must name timeout: {err}");
}

#[test]
fn models_semantic_cutoff_stays_picked_value() {
    // Pick-then-pin from the live threshold sweep (46 scored cases,
    // highest cutoff preserving the max hit-rate): the shipped 0.6 is
    // the serving backstop. A default change is a calibration event —
    // name the old value in the diff and re-run the sweep.
    let _g = lock();
    assert!(
        (Settings::default().semantic_search.threshold - 0.6).abs() < f32::EPSILON,
        "picked cutoff drifted"
    );
}

#[test]
fn models_point_threshold_validation_pins() {
    let _g = lock();
    let mut models = ModelsConfig::default();
    let pair = models.points.get_mut("recall_relevance").unwrap();
    pair.act = 0.4;
    pair.review = 0.6;
    let err = models.validate().expect_err("inverted points must refuse");
    assert!(err.contains("recall_relevance"), "must name point: {err}");
    assert!(err.contains("threshold_act"), "must name act: {err}");

    let pair = models.points.get_mut("recall_relevance").unwrap();
    pair.act = 1.4;
    pair.review = 0.4;
    let err = models.validate().expect_err("out-of-range must refuse");
    assert!(err.contains("recall_relevance"), "must name point: {err}");
}

#[test]
fn models_decision_record_resolves_directly_without_aliases() {
    let _g = lock();
    let modern = r#"
[models.decision]
enabled = true
backend = "remote"
base_url = "http://127.0.0.1:8100"
model = "judge"
timeout_ms = 1500
mode = "shadow"

[models.embedding]
enabled = true
base_url = "http://127.0.0.1:8200"
model = "embed"
"#;
    let (_d, p) = write_tmp(modern);
    let settings = Settings::load_from(&p).unwrap();
    assert!(settings.models.decision.enabled);
    let resolved = settings.models.resolved(&settings.semantic_search);
    assert_eq!(resolved.decision.base_url, "http://127.0.0.1:8100");
    assert_eq!(resolved.decision.model, "judge");
    assert_eq!(resolved.decision.timeout_ms, 1500);
    assert_eq!(resolved.decision.mode, "shadow");
    // Repeated resolution never re-warns and never drifts.
    let ra2 = settings.models.resolved(&settings.semantic_search);
    assert_eq!(
        toml::to_string(&ra2).unwrap(),
        toml::to_string(&resolved).unwrap()
    );
}

#[test]
fn models_warns_at_most_once_for_legacy_aliases() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tracing_subscriber::layer::{Context, SubscriberExt};
    use tracing_subscriber::util::SubscriberInitExt;

    static COUNT: AtomicUsize = AtomicUsize::new(0);
    struct Counter;
    impl<S> tracing_subscriber::Layer<S> for Counter
    where
        S: tracing::Subscriber,
    {
        fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
            if event.metadata().level() == &tracing::Level::WARN {
                COUNT.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    let _g = lock();
    let (_d, p) = write_tmp("[semantic_search]\nremote_url = \"http://127.0.0.1:8200\"\n");
    let settings = Settings::load_from(&p).unwrap();
    let before = COUNT.load(Ordering::SeqCst);
    let _guard = tracing_subscriber::registry().with(Counter).set_default();
    for _ in 0..3 {
        let _ = settings.models.resolved(&settings.semantic_search);
    }
    let delta = COUNT.load(Ordering::SeqCst) - before;
    assert!(
        delta <= 1,
        "legacy alias must warn at most once, warned {delta}x"
    );
}

#[test]
fn models_env_nesting_overrides_table() {
    let _g = lock();
    unsafe {
        std::env::set_var("CI_MODELS__DECISION__BASE_URL", "http://127.0.0.1:9999");
        std::env::set_var("CI_MODELS__DECISION__ENABLED", "true");
    }
    let (_d, p) = write_tmp("");
    let settings = Settings::load_from(&p).unwrap();
    unsafe {
        std::env::remove_var("CI_MODELS__DECISION__BASE_URL");
        std::env::remove_var("CI_MODELS__DECISION__ENABLED");
    }
    assert_eq!(settings.models.decision.base_url, "http://127.0.0.1:9999");
    assert!(settings.models.decision.enabled);
}

#[test]
fn models_decision_gates_env_overrides_are_schema_known() {
    let _g = lock();
    unsafe {
        std::env::set_var("CODANNA_MODELS__DECISION_GATES__SUPPRESS", "true");
        std::env::set_var("CODANNA_MODELS__DECISION_GATES__DEMOTE", "false");
        std::env::set_var("CODANNA_MODELS__DECISION_GATES__CHOICE", "true");
    }
    let (_d, p) = write_tmp("");
    let loaded = codanna::config::layered::load_stack(Some(&p), false).unwrap();
    unsafe {
        std::env::remove_var("CODANNA_MODELS__DECISION_GATES__SUPPRESS");
        std::env::remove_var("CODANNA_MODELS__DECISION_GATES__DEMOTE");
        std::env::remove_var("CODANNA_MODELS__DECISION_GATES__CHOICE");
    }
    assert!(loaded.settings.models.decision_gates.suppress);
    assert!(!loaded.settings.models.decision_gates.demote);
    assert!(loaded.settings.models.decision_gates.choice);
}
