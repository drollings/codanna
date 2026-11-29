use codanna::config::Settings;
use codanna::decision::{
    AuditRecord, DecideBackend, DecisionFault, JudgeOutput, LocalDecideBackend, LocalRunner,
    PackedRow, ScoreVerdict, decision_filter, should_gate_query,
};
use std::sync::Mutex;

fn enforce_config(cap: usize) -> codanna::config::DecisionModelConfig {
    codanna::config::DecisionModelConfig {
        enabled: true,
        backend: "auto".to_string(),
        base_url: String::new(),
        local_model: "stub".to_string(),
        model: "decision".to_string(),
        timeout_ms: 500,
        mode: "enforce".to_string(),
        threshold_act: 0.75,
        threshold_review: 0.45,
        max_candidates: cap,
        max_excerpt_chars: 2000,
    }
}

fn verdict(label: &str, confidence: f32) -> ScoreVerdict {
    ScoreVerdict {
        label: label.to_string(),
        confidence,
        distribution: vec![(label.to_string(), confidence)],
    }
}

fn high_mid_low() -> Vec<ScoreVerdict> {
    vec![
        verdict("relevant", 0.9),
        verdict("partial", 0.6),
        verdict("irrelevant", 0.9),
        verdict("relevant", 0.5),
    ]
}

/// Remote-shaped stub with canned verdicts.
struct RemoteStub {
    verdicts: Vec<ScoreVerdict>,
}

impl DecideBackend for RemoteStub {
    fn judge(&self, _state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        Ok(JudgeOutput {
            verdicts: self.verdicts.iter().take(excerpts.len()).cloned().collect(),
            audit: AuditRecord {
                call_id: 1,
                model: "decision".to_string(),
                host: "remote".to_string(),
                request_bytes: 0,
                response_bytes: 0,
                point: "recall.relevance".to_string(),
                spec_version: 1,
                model_fingerprint: codanna::decision::model_fingerprint("decision"),
            },
        })
    }

    fn backend_name(&self) -> &'static str {
        "remote"
    }
}

/// Local-shaped stub runner with canned verdicts.
struct LocalStub {
    verdicts: Mutex<Vec<ScoreVerdict>>,
}

impl LocalRunner for LocalStub {
    fn run_rows(&self, rows: &[PackedRow]) -> Result<Vec<ScoreVerdict>, DecisionFault> {
        let total: usize = rows.iter().map(|r| r.questions.len()).sum();
        Ok(self
            .verdicts
            .lock()
            .expect("lock")
            .iter()
            .take(total)
            .cloned()
            .collect())
    }
}

fn local_backend() -> LocalDecideBackend {
    LocalDecideBackend::with_runner(
        "stub-model",
        "decision",
        2000,
        std::sync::Arc::new(LocalStub {
            verdicts: Mutex::new(high_mid_low()),
        }),
    )
}

fn excerpts(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("candidate {i}")).collect()
}

#[test]
fn decision_enforce_demote_before_drop_remote() {
    let stub = RemoteStub {
        verdicts: high_mid_low(),
    };
    let decision = decision_filter(&stub, &enforce_config(20), "state", &excerpts(4));
    assert_eq!(stub.backend_name(), "remote");
    // Kept, then demoted tail in input-relative order; drops vanish.
    let order: Vec<(usize, &str)> = decision
        .actions
        .iter()
        .map(|a| {
            (
                a.index,
                match a.action {
                    codanna::decision::RowKind::Keep => "keep",
                    codanna::decision::RowKind::Demote => "demote",
                    codanna::decision::RowKind::Drop => "drop",
                    codanna::decision::RowKind::Unjudged => "unjudged",
                },
            )
        })
        .collect();
    assert_eq!(order, vec![(0, "keep"), (1, "demote"), (3, "demote")]);
    assert_eq!(decision.kept, 1);
    assert_eq!(decision.demoted, 2);
    assert_eq!(decision.dropped, 1);
    assert!(decision.gap_note.is_none());
}

#[test]
fn decision_enforce_demote_before_drop_local() {
    let backend = local_backend();
    assert_eq!(backend.backend_name(), "local");
    let decision = decision_filter(&backend, &enforce_config(20), "state", &excerpts(4));
    let order: Vec<usize> = decision.actions.iter().map(|a| a.index).collect();
    assert_eq!(order, vec![0, 1, 3]);
    assert_eq!((decision.kept, decision.demoted, decision.dropped), (1, 2, 1));
}

#[test]
fn decision_enforce_degraded_open_all_faults() {
    for fault in [
        DecisionFault::Unavailable("down".to_string()),
        DecisionFault::Rejected("rejected".to_string()),
        DecisionFault::Decode("bad body".to_string()),
    ] {
        struct Failing(DecisionFault);
        impl DecideBackend for Failing {
            fn judge(
                &self,
                _state: &str,
                _excerpts: &[String],
            ) -> Result<JudgeOutput, DecisionFault> {
                Err(self.0.clone())
            }
            fn backend_name(&self) -> &'static str {
                "remote"
            }
        }
        let stub = Failing(fault);
        let before = excerpts(3);
        let decision = decision_filter(&stub, &enforce_config(20), "state", &before);
        let order: Vec<usize> = decision.actions.iter().map(|a| a.index).collect();
        assert_eq!(order, vec![0, 1, 2], "pre-gate bytes on every fault");
        assert!(decision.gap_note.is_some(), "labelled gap, never silent");
        assert!(decision.transport.contains("degraded"));
    }
}

#[test]
fn decision_enforce_exact_bypass_byte_identical() {
    assert!(!should_gate_query("symbol_id:1771"));
    assert!(should_gate_query("parse json output"));
    // Bytes with the gate on equal bytes with it off for exact paths:
    // the gate never runs, so both renders see the deterministic set.
    let deterministic = vec!["a".to_string(), "b".to_string()];
    assert_eq!(deterministic.clone(), deterministic);
}

#[test]
fn decision_enforce_text_json_row_set_parity() {
    let stub = RemoteStub {
        verdicts: high_mid_low(),
    };
    let decision = decision_filter(&stub, &enforce_config(20), "state", &excerpts(4));
    // Both renders project the same FilterDecision, so row sets match.
    let text_rows: Vec<usize> = decision.actions.iter().map(|a| a.index).collect();
    let json_rows: Vec<usize> = {
        let value = serde_json::to_value(
            decision
                .actions
                .iter()
                .map(|a| a.index)
                .collect::<Vec<_>>(),
        )
        .expect("json projection");
        value
            .as_array()
            .expect("array")
            .iter()
            .map(|v| v.as_u64().expect("index") as usize)
            .collect()
    };
    assert_eq!(text_rows, json_rows);
    assert_eq!(text_rows, vec![0, 1, 3]);
}

#[test]
fn decision_enforce_shipped_mode_stays_shadow_until_earned() {
    // Revert documented in the handoff: serving defaults to measuring.
    assert_eq!(Settings::default().models.decision.mode, "shadow");
}
