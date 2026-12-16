//! Budgets, timeouts, and doc coverage: every bound lives at one choke.

use codanna::config::Settings;
use codanna::decision::{
    CHAT_MAX_CHARS, DecideBackend, DecisionFault, JudgeOutput, LADDER_BREAKER_COOLDOWN_MS,
    LADDER_BREAKER_THRESHOLD, LADDER_CACHE_CAPACITY, MAX_QUESTIONS_PER_ROW, ScoreVerdict,
    decision_filter, pack_rows, truncate_excerpt,
};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn lock() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn budget_defaults_stay_sane() {
    let _g = lock();
    const {
        assert!(CHAT_MAX_CHARS > 0);
        assert!(LADDER_CACHE_CAPACITY > 0 && LADDER_CACHE_CAPACITY <= 1024);
        assert!(LADDER_BREAKER_THRESHOLD > 0);
        assert!(LADDER_BREAKER_COOLDOWN_MS > 0);
    }
    let settings = Settings::default();
    assert!(settings.models.decision.timeout_ms > 0);
    assert!(settings.models.chat.timeout_ms > 0);
    assert!(settings.models.embedding.timeout_ms > 0);
    assert!(settings.models.decision.max_candidates > 0);
    assert!(settings.models.decision.max_excerpt_chars > 0);
}

#[test]
fn excerpt_cap_never_splits_a_character() {
    let _g = lock();
    assert_eq!(truncate_excerpt("héllo", 4), "héll");
    assert_eq!(truncate_excerpt("héllo", 0), "");
    assert_eq!(truncate_excerpt("short", 100), "short");
    // Idempotent: capping twice caps once.
    let once = truncate_excerpt(&"x".repeat(5000), 2000);
    assert_eq!(once.chars().count(), 2000);
    assert_eq!(truncate_excerpt(&once, 2000), once);
}

struct Counting {
    seen: Mutex<usize>,
}

impl DecideBackend for Counting {
    fn judge(&self, _state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        use codanna::decision::{AuditRecord, model_fingerprint};
        *self.seen.lock().unwrap() = excerpts.len();
        Ok(JudgeOutput {
            verdicts: excerpts
                .iter()
                .map(|_| ScoreVerdict {
                    label: "relevant".to_string(),
                    confidence: 0.9,
                    distribution: vec![("relevant".to_string(), 0.9)],
                })
                .collect(),
            audit: AuditRecord {
                call_id: 1,
                model: "m".to_string(),
                host: "h".to_string(),
                request_bytes: 0,
                response_bytes: 0,
                point: "recall.relevance".to_string(),
                spec_version: 1,
                model_fingerprint: model_fingerprint("m"),
            },
        })
    }
    fn backend_name(&self) -> &'static str {
        "script"
    }
}

#[test]
fn judge_cap_bounds_every_call() {
    let _g = lock();
    let config = codanna::config::DecisionModelConfig {
        enabled: true,
        mode: "shadow".to_string(),
        max_candidates: 5,
        ..Default::default()
    };
    let backend = Counting {
        seen: Mutex::new(0),
    };
    let excerpts: Vec<String> = (0..12).map(|i| format!("excerpt {i}")).collect();
    let filtered = decision_filter(&backend, &config, "s", &excerpts);
    assert_eq!(*backend.seen.lock().unwrap(), 5, "head capped");
    assert_eq!(filtered.unjudged, 7, "tail passes through");
    assert_eq!(filtered.attempted, 12);
}

#[test]
fn pack_rows_respects_row_and_token_budgets() {
    let _g = lock();
    let excerpts: Vec<String> = (0..20).map(|i| format!("excerpt {i}")).collect();
    let rows = pack_rows("state", &excerpts, 2000);
    assert!(
        rows.len() >= 2,
        "20 questions exceed one row: {}",
        rows.len()
    );
    assert!(
        rows.iter()
            .all(|r| r.questions.len() <= MAX_QUESTIONS_PER_ROW)
    );
    let total: usize = rows.iter().map(|r| r.questions.len()).sum();
    assert_eq!(total, 20, "no question lost or duplicated");
}

const README: &str = include_str!("../README.md");

#[test]
fn docs_name_every_new_key_and_contract() {
    let _g = lock();
    for key in [
        "[models.chat]",
        "[models.decision]",
        "[models.embedding]",
        "timeout_ms",
        "max_candidates",
        "max_excerpt_chars",
        "symbol_id:",
        "degrades open",
        "decision-registry.json",
        "--promote",
        "allowlist",
        "shadow",
        "enforce",
    ] {
        assert!(README.contains(key), "docs name {key}");
    }
}
