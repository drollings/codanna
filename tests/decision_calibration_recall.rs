use codanna::config::RecallConfig;
use codanna::query::{load_goldens, run_recall_sweep, sweep_candidates};

const GOLDEN_REPORT: &str =
    include_str!("../src/query/recall_report_golden.json");

#[test]
fn decision_calibration_recall_sweep_brackets_defaults() {
    let pairs = sweep_candidates();
    assert_eq!(pairs.len(), 9);
    assert!(pairs.contains(&(0.7, 0.2)));
    assert!(pairs.iter().all(|(s, m)| (0.0..=1.0).contains(s) && *m >= 0.0));
}

#[test]
fn decision_calibration_recall_exact_controls_bypass_judging() {
    let goldens = load_goldens().expect("goldens parse");
    let report = run_recall_sweep(&goldens);
    let exact = goldens
        .pairs
        .iter()
        .filter(|p| p.control == Some(codanna::query::Control::Exact))
        .count();
    assert!(exact >= 3);
    // Exact-id rows never enter the gate; judged covers the rest exactly.
    assert_eq!(report.attempted, report.judged);
    assert_eq!(
        report.judged,
        report.relevant_total + report.irrelevant_total
    );
}

#[test]
fn decision_calibration_recall_shipped_defaults_unchanged() {
    let cfg = RecallConfig::default();
    assert!((cfg.steer_threshold - 0.7).abs() < f32::EPSILON);
    assert!((cfg.vector_margin - 0.2).abs() < f32::EPSILON);
}

#[test]
fn decision_calibration_recall_deterministic_sans_timings() {
    let goldens = load_goldens().expect("goldens parse");
    let a = run_recall_sweep(&goldens);
    let b = run_recall_sweep(&goldens);
    assert_eq!(a.stable_json(), b.stable_json());
}

#[test]
fn decision_calibration_recall_golden_report_diff() {
    let goldens = load_goldens().expect("goldens parse");
    let report = run_recall_sweep(&goldens);
    assert_eq!(report.stable_json(), GOLDEN_REPORT.trim_end());
}

#[test]
#[ignore = "red battery: fails until the enforcing tree exists, then passes only on the calibrated configuration"]
fn decision_calibration_recall_enforcement_battery_live_only() {
    panic!("requires ladder, gate, and earned thresholds; see the calibration report");
}
