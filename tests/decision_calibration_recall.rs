use codanna::config::RecallConfig;
use codanna::query::{load_goldens, run_recall_sweep, sweep_candidates};

const GOLDEN_REPORT: &str = include_str!("../src/query/recall_report_golden.json");

#[test]
fn decision_calibration_recall_sweep_brackets_defaults() {
    let pairs = sweep_candidates();
    assert_eq!(pairs.len(), 9);
    assert!(pairs.contains(&(0.7, 0.2)));
    assert!(
        pairs
            .iter()
            .all(|(s, m)| (0.0..=1.0).contains(s) && *m >= 0.0)
    );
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

/// Hermetic margin instrument: scripted finite vector scores straddling
/// the proposed margins, grounded in versioned fixture excerpts, scored
/// through the normal gate. Two margin settings must yield different
/// outcomes (the instrument binds); `None`-score and empty-term controls
/// must not bind (the setting is a no-op there).
#[test]
fn decision_calibration_recall_margin_binds_only_with_finite_scores() {
    use codanna::query::{GatePolicy, GroundedHit, Rung, apply_gate, load_goldens};
    let goldens = load_goldens().expect("goldens parse");
    // Versioned fixture excerpts as the content base: the instrument
    // measures the rule, never invented text.
    let excerpt: String = goldens.pairs[0]
        .relevant
        .first()
        .cloned()
        .unwrap_or_default();
    assert!(
        !excerpt.trim().is_empty(),
        "fixture excerpt anchors the hits"
    );
    // Terms grounded in every hit so only the margin decides.
    let terms = vec!["the".to_string()];
    let hit = |score: Option<f32>| GroundedHit {
        id: format!("h{score:?}"),
        name: "the fixture hit".to_string(),
        content: format!("the fixture hit {excerpt}"),
        doc: String::new(),
        vector_score: score,
        edge_names: Vec::new(),
    };
    // Best 0.90; challenger 0.78 sits 0.12 below best: inside a 0.2
    // margin, outside a 0.1 margin. Distant 0.50 stays out at both.
    let hits = vec![hit(Some(0.90)), hit(Some(0.78)), hit(Some(0.50))];
    let policy = GatePolicy {
        fail_open: false,
        strict: true,
    };
    let attempted = &[Rung::Precise, Rung::Vector];
    let wide = apply_gate(&hits, &terms, 0.2, &policy, attempted);
    let narrow = apply_gate(&hits, &terms, 0.1, &policy, attempted);
    assert!(
        wide.kept.contains(&0) && wide.kept.contains(&1),
        "wide margin keeps the near challenger"
    );
    assert!(
        !wide.kept.contains(&2),
        "distant vector evidence stays out at both margins"
    );
    assert!(
        narrow.kept.contains(&0) && !narrow.kept.contains(&1),
        "narrow margin drops it"
    );
    assert_ne!(
        wide.kept, narrow.kept,
        "two settings, two outcomes: the instrument binds"
    );

    // No-op controls: the margin never binds without finite scores.
    let unscored = vec![hit(None), hit(None)];
    let wide = apply_gate(&unscored, &terms, 0.2, &policy, attempted);
    let narrow = apply_gate(&unscored, &terms, 0.1, &policy, attempted);
    assert_eq!(
        wide.kept, narrow.kept,
        "margin is a no-op over unscored hits"
    );
    assert_eq!(wide.kept.len(), 2, "unscored hits ground on terms alone");
    // Vacuous terms lift the grounding floor, but the margin still
    // binds scored hits: 2 kept wide, 1 kept narrow.
    let wide = apply_gate(&hits, &[], 0.2, &policy, attempted);
    let narrow = apply_gate(&hits, &[], 0.1, &policy, attempted);
    assert_eq!(wide.kept.len(), 2);
    assert_eq!(narrow.kept.len(), 1, "margin binds even over vacuous terms");
}
