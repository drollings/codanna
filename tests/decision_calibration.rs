use codanna::config::Settings;
use codanna::decision::{
    AuditRecord, BASELINE_RECALL, Control, DecideBackend, DecisionFault, Expected, JudgeOutput,
    load_goldens, run_report, should_gate_query, sweep_candidates,
};

const GOLDEN_REPORT: &str = include_str!("../src/decision/calibration_report_golden.json");

struct DownBackend;

impl DecideBackend for DownBackend {
    fn judge(&self, _state: &str, _excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        Err(DecisionFault::Unavailable(
            "test-transport-down".to_string(),
        ))
    }

    fn backend_name(&self) -> &'static str {
        "remote"
    }
}

fn test_audit() -> AuditRecord {
    AuditRecord {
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

#[test]
fn decision_calibration_goldens_frozen_and_grouped() {
    let goldens = load_goldens().expect("goldens parse");
    assert_eq!(goldens.version, 1);
    let rel = goldens
        .pairs
        .iter()
        .filter(|p| matches!(p.expected, Expected::Relevant))
        .count();
    assert!(rel >= 6, "frozen relevant pairs: {rel}");
    let exact = goldens
        .pairs
        .iter()
        .filter(|p| p.control == Some(Control::Exact))
        .count();
    assert!(exact >= 3, "frozen exact-id controls: {exact}");
    let prov = goldens
        .pairs
        .iter()
        .filter(|p| p.control == Some(Control::Provenance))
        .count();
    assert!(prov >= 2, "frozen provenance controls: {prov}");
}

#[test]
fn decision_calibration_controls_never_fire() {
    let goldens = load_goldens().expect("goldens parse");
    for pair in &goldens.pairs {
        if pair.control.is_some() && pair.query.starts_with("symbol_id:") {
            assert!(
                !should_gate_query(&pair.query),
                "exact control bypasses the gate: {}",
                pair.id
            );
        }
    }
}

#[test]
fn decision_calibration_defaults_unchanged_without_bars() {
    let cfg = Settings::default().models.decision;
    assert!((cfg.threshold_act - 0.75).abs() < f32::EPSILON);
    assert!((cfg.threshold_review - 0.45).abs() < f32::EPSILON);
    assert_eq!(BASELINE_RECALL, 1.0);
}

#[test]
fn decision_calibration_sweep_brackets_defaults() {
    let pairs = sweep_candidates();
    assert_eq!(pairs.len(), 9);
    assert!(pairs.contains(&(0.75, 0.45)));
    assert!(pairs.iter().all(|(a, r)| r <= a));
}

#[test]
fn decision_calibration_report_unmet_without_live_judge() {
    let goldens = load_goldens().expect("goldens parse");
    let report = run_report(&goldens, &DownBackend, "remote", "decision");
    assert_eq!(report.judged, 0);
    assert!(!report.bars_met);
    assert!(report.selected.is_none());
    assert!(!report.postmortem.is_empty());
    assert_eq!(report.candidates.len(), 9);
    assert_eq!(report.control_drops, 0);
    let _ = test_audit();
}

#[test]
fn decision_calibration_report_deterministic_sans_timings() {
    let goldens = load_goldens().expect("goldens parse");
    let a = run_report(&goldens, &DownBackend, "remote", "decision");
    let b = run_report(&goldens, &DownBackend, "remote", "decision");
    assert_eq!(a.stable_json(), b.stable_json());
}

#[test]
fn decision_calibration_golden_report_diff() {
    let goldens = load_goldens().expect("goldens parse");
    let report = run_report(&goldens, &DownBackend, "remote", "decision");
    assert_eq!(report.stable_json(), GOLDEN_REPORT.trim_end());
}

#[test]
fn decision_calibration_local_backend_unmet_without_model() {
    use codanna::decision::LocalDecideBackend;
    let goldens = load_goldens().expect("goldens parse");
    let backend = LocalDecideBackend::new("/no/such/decision/model.onnx", "decision", 2000);
    let report = run_report(&goldens, &backend, "local", "decision");
    assert_eq!(report.judged, 0);
    assert!(!report.bars_met);
    assert!(report.selected.is_none());
    assert!(!report.postmortem.is_empty());
}

#[test]
#[ignore = "red battery: fails until enforcement exists, then passes only on the calibrated pair with a live judge"]
fn decision_calibration_enforcement_battery_live_only() {
    panic!("requires a live backend and earned thresholds; see the calibration report");
}
