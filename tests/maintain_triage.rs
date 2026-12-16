//! Static triage table plus the model rung through a stub backend.

use codanna::config::DecisionModelConfig;
use codanna::decision::{AuditRecord, AuthOutcome, DecideBackend, DecisionFault, JudgeOutput};
use codanna::maintain::triage_residual;
use codanna::maintain::{TriageVerdict, fix_class_for_code, is_denied_code, static_classify};

#[test]
fn maintain_triage_static_table_pins() {
    assert_eq!(fix_class_for_code("needless_borrow"), Some("style"));
    assert_eq!(fix_class_for_code("unused_mut"), Some("removal"));
    assert_eq!(fix_class_for_code("E0432"), Some("import"));
    assert_eq!(fix_class_for_code("E0384"), Some("mut"));
    assert_eq!(fix_class_for_code("E0308"), None);
    assert!(is_denied_code("manual_foo"));
    assert!(!is_denied_code("needless_borrow"));
    assert!(matches!(
        static_classify("can't find crate foo"),
        Some(TriageVerdict::External)
    ));
    assert!(matches!(
        static_classify("warning: unused variable E0384"),
        Some(TriageVerdict::Mechanical { .. })
    ));
    assert!(matches!(
        static_classify("mismatched types E0308 expected u8"),
        Some(TriageVerdict::NeedsHuman)
    ));
    assert!(static_classify("some totally unknown prose").is_none());
}

/// Stub judge: answers `relevant` at `confidence` for every excerpt.
struct StubBackend {
    confidence: f32,
}

impl DecideBackend for StubBackend {
    fn judge(&self, _state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        Ok(JudgeOutput {
            verdicts: excerpts
                .iter()
                .map(|_| codanna::decision::ScoreVerdict {
                    label: "relevant".to_string(),
                    confidence: self.confidence,
                    distribution: vec![("relevant".to_string(), self.confidence)],
                })
                .collect(),
            audit: AuditRecord {
                call_id: 1,
                model: "stub".to_string(),
                host: "test".to_string(),
                request_bytes: 0,
                response_bytes: 0,
                point: "recall.relevance".to_string(),
                spec_version: 1,
                model_fingerprint: codanna::decision::model_fingerprint("stub"),
            },
        })
    }

    fn backend_name(&self) -> &'static str {
        "stub"
    }
}

fn authorized() -> AuthOutcome {
    AuthOutcome::Authorized {
        act: 0.75,
        review: 0.45,
    }
}

#[test]
fn maintain_triage_residual_keeps_on_confident_verdict() {
    let backend = StubBackend { confidence: 0.95 };
    let config = DecisionModelConfig {
        enabled: true,
        mode: "enforce".to_string(),
        threshold_act: 0.75,
        threshold_review: 0.45,
        ..Default::default()
    };
    let verdict = triage_residual(
        &backend,
        &config,
        "warning: unused variable",
        &["removal".to_string()],
        None,
        &authorized(),
    );
    assert!(
        matches!(verdict, TriageVerdict::Mechanical { .. }),
        "confident judge authorizes the class: {verdict:?}"
    );
}

#[test]
fn maintain_triage_residual_holds_on_weak_verdict() {
    let backend = StubBackend { confidence: 0.1 };
    let config = DecisionModelConfig {
        enabled: true,
        mode: "enforce".to_string(),
        threshold_act: 0.75,
        threshold_review: 0.45,
        ..Default::default()
    };
    let verdict = triage_residual(
        &backend,
        &config,
        "warning: unused variable",
        &["removal".to_string()],
        None,
        &authorized(),
    );
    assert!(
        matches!(verdict, TriageVerdict::NeedsHuman),
        "weak judge holds: {verdict:?}"
    );
}

#[test]
fn maintain_triage_residual_needs_human_without_classes() {
    let backend = StubBackend { confidence: 0.95 };
    let config = DecisionModelConfig::default();
    let shadow = AuthOutcome::Shadow {
        reason: "test hold".to_string(),
    };
    let verdict = triage_residual(&backend, &config, "E0308", &[], None, &shadow);
    assert!(matches!(verdict, TriageVerdict::NeedsHuman));
}
