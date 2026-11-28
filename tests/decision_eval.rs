use codanna::query::{
    BASELINE_RECALL, Expected, ScoredCase, bars_hold, eval_report, load_goldens, significant,
};

const GOLDEN_REPORT: &str = include_str!("../src/query/eval_report_golden.json");

fn class_count(class: &str) -> usize {
    load_goldens()
        .expect("goldens parse")
        .pairs
        .iter()
        .filter(|p| p.class == class)
        .count()
}

#[test]
fn decision_eval_goldens_frozen_and_grouped() {
    let goldens = load_goldens().expect("goldens parse");
    assert_eq!(goldens.version, 1);
    for class in ["definition", "caller", "conceptual", "orientation"] {
        assert!(class_count(class) >= 3, "frozen {class} pairs");
    }
    let exact = goldens
        .pairs
        .iter()
        .filter(|p| p.control == Some(codanna::query::Control::Exact))
        .count();
    assert!(exact >= 3, "frozen exact-id controls: {exact}");
    let prov = goldens
        .pairs
        .iter()
        .filter(|p| p.control == Some(codanna::query::Control::Provenance))
        .count();
    assert!(prov >= 2, "frozen provenance controls: {prov}");
    assert_eq!(BASELINE_RECALL, 1.0);
}

#[test]
fn decision_eval_controls_structurally_must_not_fire() {
    let goldens = load_goldens().expect("goldens parse");
    for pair in &goldens.pairs {
        if pair.control == Some(codanna::query::Control::Exact) {
            assert!(
                pair.query.trim().starts_with("symbol_id:"),
                "exact control bypasses every gate by form: {}",
                pair.id
            );
        }
    }
}

#[test]
fn decision_eval_baseline_serves_all_with_zero_control_fires() {
    let goldens = load_goldens().expect("goldens parse");
    let mut cases = Vec::new();
    for pair in &goldens.pairs {
        for _ in &pair.relevant {
            cases.push(ScoredCase {
                expected: Expected::Relevant,
                control: pair.control.is_some(),
                kept: true,
            });
        }
        for _ in &pair.irrelevant {
            cases.push(ScoredCase {
                expected: Expected::Irrelevant,
                control: false,
                kept: true,
            });
        }
    }
    let report = eval_report(&cases);
    assert_eq!(report.control_fires, 0);
    assert_eq!(report.recall, Some(1.0));
    assert!(!report.postmortem.is_empty());
    assert!(bars_hold(report.recall, report.control_fires, 1, 1.0));
    assert!(!bars_hold(report.recall, report.control_fires, 0, 1.0));
    assert!(!significant(0.10, 0.12));
    assert!(significant(0.10, 0.16));
}

#[test]
fn decision_eval_report_deterministic_sans_timings() {
    let cases = vec![
        ScoredCase {
            expected: Expected::Relevant,
            control: false,
            kept: true,
        },
        ScoredCase {
            expected: Expected::Irrelevant,
            control: false,
            kept: false,
        },
    ];
    let a = eval_report(&cases);
    let b = eval_report(&cases);
    assert_eq!(a.stable_json(), b.stable_json());
}

#[test]
fn decision_eval_golden_report_diff() {
    let goldens = load_goldens().expect("goldens parse");
    let mut cases = Vec::new();
    for pair in &goldens.pairs {
        for _ in &pair.relevant {
            cases.push(ScoredCase {
                expected: Expected::Relevant,
                control: pair.control.is_some(),
                kept: true,
            });
        }
        for _ in &pair.irrelevant {
            cases.push(ScoredCase {
                expected: Expected::Irrelevant,
                control: false,
                kept: true,
            });
        }
    }
    let report = eval_report(&cases);
    assert_eq!(report.stable_json(), GOLDEN_REPORT.trim_end());
}

#[test]
#[ignore = "red battery: fails until the enforcing tree exists, then passes only on the calibrated configuration"]
fn decision_eval_enforcement_battery_live_only() {
    panic!("requires ladder, gate, and earned thresholds; see the calibration milestone");
}
