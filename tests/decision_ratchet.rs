use codanna::query::{GAP_TRUNCATED, Intent, apply_budget, budget_for, classify, finalize_output};

#[test]
fn decision_ratchet_recall_docs_cover_keys_and_contracts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("settings.toml");
    codanna::config::Settings::default()
        .save(&path)
        .expect("save with comments");
    let text = std::fs::read_to_string(&path).expect("read back");
    for key in [
        "[recall]",
        "enabled",
        "mode",
        "intent",
        "ladder",
        "gate",
        "steer_threshold",
        "vector_margin",
        "max_candidates",
    ] {
        assert!(text.contains(key), "generated config documents {key}");
    }
    for contract in [
        "CI_RECALL__",
        "Fail-closed",
        "shadow",
        "enforce",
        "symbol_id:",
        "Degraded:",
        "Budgets:",
        "Cards:",
        "Calibration:",
        "14/14",
    ] {
        assert!(
            text.contains(contract),
            "generated config documents {contract}"
        );
    }
}

#[test]
fn decision_ratchet_budgets_enforced_at_choke_point() {
    for intent in [
        Intent::Exact,
        Intent::Definition,
        Intent::CallerSeeking,
        Intent::Conceptual,
        Intent::Orientation,
        Intent::Unknown,
    ] {
        let cap = budget_for(intent);
        assert!(cap > 0, "every intent has a budget");
        if cap == usize::MAX {
            // Exact lookups serve whole rows; nothing to cap.
            let (same, gap) = apply_budget(&"y".repeat(10_000), intent);
            assert_eq!(same.chars().count(), 10_000);
            assert!(gap.is_none());
            continue;
        }
        let over = "y".repeat(cap.saturating_add(50));
        let (cut, gap) = apply_budget(&over, intent);
        assert_eq!(cut.chars().count(), cap);
        assert_eq!(gap.expect("overflow is labelled").kind, GAP_TRUNCATED);
        let (same, gap) = apply_budget("small", intent);
        assert_eq!(same, "small");
        assert!(gap.is_none());
    }
    // One cap function does the cutting; the budget never reimplements it.
    let over = "z".repeat(budget_for(Intent::Orientation) + 7);
    let (cut, _) = apply_budget(&over, Intent::Orientation);
    assert_eq!(
        cut,
        codanna::decision::truncate_excerpt(&over, budget_for(Intent::Orientation))
    );
    // Under-budget renders pass through byte-identical on every intent.
    let body = "Found 1 result(s) for 'helper':\n\n1. helper\n";
    for intent in [Intent::Orientation, Intent::Definition, Intent::Unknown] {
        let query = match intent {
            Intent::Orientation => "project layout overview",
            Intent::Definition => "what is helper",
            _ => "helper overhaul",
        };
        assert_eq!(finalize_output(body.to_string(), query), body);
    }
    // Overflow is labelled in place, never silently dropped.
    let big = "w".repeat(budget_for(Intent::Definition) + 3);
    let capped = finalize_output(big, "what is helper");
    assert!(capped.contains(GAP_TRUNCATED));
}

fn score_verdict(label: &str, confidence: f32) -> codanna::decision::ScoreVerdict {
    codanna::decision::ScoreVerdict {
        label: label.to_string(),
        confidence,
        distribution: vec![(label.to_string(), confidence)],
    }
}

fn decision_audit() -> codanna::decision::AuditRecord {
    codanna::decision::AuditRecord {
        call_id: 1,
        model: "decision".to_string(),
        host: "stub".to_string(),
        request_bytes: 0,
        response_bytes: 0,
        point: "recall.relevance".to_string(),
        spec_version: 1,
        model_fingerprint: codanna::decision::model_fingerprint("decision"),
    }
}

struct CannedBackend {
    labels: Vec<(&'static str, f32)>,
    sends: std::sync::atomic::AtomicUsize,
}

impl CannedBackend {
    fn new(labels: Vec<(&'static str, f32)>) -> Self {
        Self {
            labels,
            sends: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn sends(&self) -> usize {
        self.sends.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl codanna::decision::DecideBackend for CannedBackend {
    fn judge(
        &self,
        _state: &str,
        excerpts: &[String],
    ) -> Result<codanna::decision::JudgeOutput, codanna::decision::DecisionFault> {
        self.sends.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(self.labels.len(), excerpts.len(), "script covers the batch");
        Ok(codanna::decision::JudgeOutput {
            verdicts: self
                .labels
                .iter()
                .map(|(label, confidence)| score_verdict(label, *confidence))
                .collect(),
            audit: decision_audit(),
        })
    }

    fn backend_name(&self) -> &'static str {
        "canned"
    }
}

struct DownBackend {
    sends: std::sync::atomic::AtomicUsize,
}

impl DownBackend {
    fn new() -> Self {
        Self {
            sends: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn sends(&self) -> usize {
        self.sends.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl codanna::decision::DecideBackend for DownBackend {
    fn judge(
        &self,
        _state: &str,
        _excerpts: &[String],
    ) -> Result<codanna::decision::JudgeOutput, codanna::decision::DecisionFault> {
        self.sends.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Err(codanna::decision::DecisionFault::Unavailable(
            "canned-down".to_string(),
        ))
    }

    fn backend_name(&self) -> &'static str {
        "down"
    }
}

#[test]
fn decision_ratchet_ladder_honesty_and_breaker_silence() {
    use codanna::decision::{DecisionPoint, Ladder, LadderCtx, Rung};
    let ladder = Ladder::with_bounds(16, 2, 60_000).expect("ladder builds");
    let backend = CannedBackend::new(vec![("relevant", 0.95), ("irrelevant", 0.10)]);
    let ctx = LadderCtx {
        point: DecisionPoint::RecallRelevance,
        model: "decision",
        endpoint: "stub",
        bypass: false,
        spec_version: 1,
    };
    let excerpts = vec!["alpha excerpt".to_string(), "beta excerpt".to_string()];
    let first = ladder.judge_rows(&backend, &ctx, "state", &excerpts);
    assert_eq!(first.rungs, vec![Rung::Judged, Rung::Judged]);
    assert!(!first.degraded);
    assert_eq!(ladder.cache_len(), 2);
    assert!(!ladder.breaker_open());
    let labels: Vec<_> = first
        .verdicts
        .iter()
        .map(|verdict| verdict.as_ref().expect("judged verdict").label.as_str())
        .collect();
    assert_eq!(labels, vec!["relevant", "irrelevant"]);

    let second = ladder.judge_rows(&backend, &ctx, "state", &excerpts);
    assert_eq!(second.rungs, vec![Rung::Cache, Rung::Cache]);
    assert_eq!(backend.sends(), 1, "cached rows never redial");
    let relabelled: Vec<_> = second
        .verdicts
        .iter()
        .map(|verdict| verdict.as_ref().expect("cached verdict").label.as_str())
        .collect();
    assert_eq!(
        first
            .verdicts
            .iter()
            .map(|verdict| verdict.as_ref().expect("judged verdict").label.as_str())
            .collect::<Vec<_>>(),
        relabelled,
        "cache serves identical labels"
    );

    let bypass = LadderCtx {
        point: DecisionPoint::RecallRelevance,
        model: "decision",
        endpoint: "stub",
        bypass: true,
        spec_version: 1,
    };
    let ruled = ladder.judge_rows(&backend, &bypass, "state", &excerpts);
    assert_eq!(ruled.rungs, vec![Rung::Rule, Rung::Rule]);
    assert!(ruled.verdicts.iter().all(Option::is_none));
    assert_eq!(backend.sends(), 1, "bypass still makes no send");

    let down = DownBackend::new();
    let breaker_ladder = Ladder::with_bounds(16, 2, 60_000).expect("ladder builds");
    let _ = breaker_ladder.judge_rows(&down, &ctx, "s", &["a".to_string()]);
    let _ = breaker_ladder.judge_rows(&down, &ctx, "s", &["b".to_string()]);
    assert!(breaker_ladder.breaker_open());
    let third = breaker_ladder.judge_rows(&down, &ctx, "s", &["c".to_string()]);
    assert_eq!(third.rungs, vec![Rung::Fallback]);
    assert!(third.degraded);
    assert_eq!(down.sends(), 2, "open breaker suppresses new sends");
}

#[test]
fn decision_ratchet_redaction_covers_secret_shapes() {
    use fluent_decision::decision::anonymize_hook;
    let hook = anonymize_hook();
    let api_key = format!("api_key={}", "A".repeat(32));
    let cases = [
        (
            "server 192.168.1.1 is down".to_string(),
            "[IP_ADDRESS]",
            "192.168.1.1",
        ),
        (api_key, "[REDACTED]", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"),
        (
            "mail user@example.com today".to_string(),
            "[EMAIL]",
            "user@example.com",
        ),
    ];
    for (raw, marker, secret) in &cases {
        let scrubbed = hook(raw);
        assert!(
            scrubbed.contains(marker),
            "redaction missing {marker}: {scrubbed}"
        );
        assert!(
            !scrubbed.contains(secret),
            "secret leaked through redaction: {scrubbed}"
        );
    }
}

#[test]
fn decision_ratchet_intent_rules_are_structural() {
    assert_eq!(classify("symbol_id:42").intent, Intent::Exact);
    assert_eq!(classify("src/explain/retrieval.rs").intent, Intent::Exact);
    assert_eq!(classify("authenticate_user").intent, Intent::Definition);
    assert_eq!(
        classify("who calls authenticate_user").intent,
        Intent::CallerSeeking
    );
    assert_eq!(
        classify("flibbertigibbet wobble quark").intent,
        Intent::Unknown
    );
}
