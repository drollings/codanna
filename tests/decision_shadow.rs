use codanna::config::DecisionModelConfig;
use codanna::decision::{
    DecideBackend, DecisionFault, JudgeOutput, RowKind, ScoreVerdict, build_excerpt,
    decision_filter, should_gate_query,
};
use std::sync::Mutex;

fn shadow_config(cap: usize) -> DecisionModelConfig {
    DecisionModelConfig {
        enabled: true,
        backend: "remote".to_string(),
        base_url: "http://127.0.0.1:9".to_string(),
        local_model: String::new(),
        model: "decision".to_string(),
        timeout_ms: 500,
        mode: "shadow".to_string(),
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

/// Counting stub: records calls without any network.
struct StubBackend {
    calls: Mutex<usize>,
    received: Mutex<usize>,
    verdicts: Vec<ScoreVerdict>,
    fault: Option<DecisionFault>,
}

impl StubBackend {
    fn judging(verdicts: Vec<ScoreVerdict>) -> Self {
        Self {
            calls: Mutex::new(0),
            received: Mutex::new(0),
            verdicts,
            fault: None,
        }
    }

    fn failing(fault: DecisionFault) -> Self {
        Self {
            calls: Mutex::new(0),
            received: Mutex::new(0),
            verdicts: Vec::new(),
            fault: Some(fault),
        }
    }
}

impl DecideBackend for StubBackend {
    fn judge(&self, _state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        *self.calls.lock().expect("calls") += 1;
        *self.received.lock().expect("received") = excerpts.len();
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        Ok(JudgeOutput {
            verdicts: self.verdicts.iter().take(excerpts.len()).cloned().collect(),
            audit: codanna::decision::AuditRecord {
                call_id: 1,
                model: "stub".to_string(),
                host: "stub".to_string(),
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

#[test]
fn decision_shadow_bypass_exact_id_never_calls_backend() {
    assert!(!should_gate_query("symbol_id:42"));
    assert!(!should_gate_query("  symbol_id:7  "));
    assert!(should_gate_query("parse json output"));
    // Facade contract: id-form queries skip the gate entirely.
    let stub = StubBackend::judging(vec![verdict("relevant", 0.9)]);
    let query = "symbol_id:42";
    if should_gate_query(query) {
        let _ = decision_filter(&stub, &shadow_config(20), query, &["x".to_string()]);
    }
    assert_eq!(*stub.calls.lock().expect("lock"), 0);
}

#[test]
fn decision_shadow_cap_pins_top_candidates_judged() {
    let stub = StubBackend::judging(vec![verdict("relevant", 0.9); 25]);
    let excerpts: Vec<String> = (0..25).map(|i| format!("excerpt {i}")).collect();
    let decision = decision_filter(&stub, &shadow_config(20), "state", &excerpts);
    assert_eq!(*stub.received.lock().expect("lock"), 20);
    assert_eq!(decision.attempted, 25);
    assert_eq!(decision.judged, 20);
    assert_eq!(decision.unjudged, 5);
}

#[test]
fn decision_shadow_truncation_pins_identical_caps() {
    let long = "z".repeat(4_000);
    let local = build_excerpt(Some("fn f()"), Some(&long), &["c1"], "a.rs:1", 2000);
    let remote = build_excerpt(Some("fn f()"), Some(&long), &["c1"], "a.rs:1", 2000);
    assert_eq!(local, remote, "one truncation for both backends");
    assert!(local.chars().count() <= 2000);
}

#[test]
fn decision_shadow_order_pin_serves_input_order() {
    let stub = StubBackend::judging(vec![
        verdict("irrelevant", 0.9),
        verdict("relevant", 0.9),
        verdict("partial", 0.6),
    ]);
    let excerpts = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let decision = decision_filter(&stub, &shadow_config(20), "state", &excerpts);
    let order: Vec<usize> = decision.actions.iter().map(|a| a.index).collect();
    assert_eq!(order, vec![0, 1, 2], "shadow never reorders");
    assert!(decision.actions.iter().all(|a| a.action == RowKind::Keep));
    // Tallies still measure what enforcement would do.
    assert_eq!(decision.dropped, 1);
    assert_eq!(decision.kept, 1);
}

#[test]
fn decision_shadow_transport_down_serves_unchanged_with_gap() {
    let stub = StubBackend::failing(DecisionFault::Unavailable("down".to_string()));
    let excerpts = vec!["a".to_string(), "b".to_string()];
    let decision = decision_filter(&stub, &shadow_config(20), "state", &excerpts);
    let order: Vec<usize> = decision.actions.iter().map(|a| a.index).collect();
    assert_eq!(order, vec![0, 1]);
    assert!(decision.gap_note.is_some(), "labelled gap, never silent");
    assert!(decision.transport.contains("degraded"));
}
