use codanna::query::{
    BASELINE_RECALL, Expected, ScoredCase, bars_hold, eval_report, load_goldens, significant,
};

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
fn decision_eval_report_arithmetic_and_honest_postmortem() {
    let relevant = |kept, control| ScoredCase {
        expected: Expected::Relevant,
        control,
        kept,
    };
    let irrelevant = |kept, control| ScoredCase {
        expected: Expected::Irrelevant,
        control,
        kept,
    };
    let good = eval_report(&[relevant(true, false), irrelevant(false, false)]);
    assert_eq!(good.judged, 2);
    assert_eq!(good.served_relevant, 1);
    assert_eq!(good.served_total, 1);
    assert_eq!(good.dropped_relevant, 0);
    assert_eq!(good.dropped_irrelevant, 1);
    assert_eq!(good.control_fires, 0);
    assert_eq!(good.precision, Some(1.0));
    assert_eq!(good.recall, Some(1.0));
    assert_eq!(good.fpr, Some(0.0));
    assert!(good.bars_met);
    assert!(good.postmortem.is_empty());

    let control_fire = eval_report(&[relevant(true, false), irrelevant(false, true)]);
    assert_eq!(control_fire.control_fires, 1);
    assert_eq!(control_fire.recall, Some(1.0));
    assert!(!control_fire.bars_met);
    assert!(control_fire.postmortem.contains("control"));

    let recall_miss = eval_report(&[relevant(false, false), irrelevant(false, false)]);
    assert_eq!(recall_miss.recall, Some(0.0));
    assert_eq!(recall_miss.precision, None);
    assert!(!recall_miss.bars_met);
    assert!(recall_miss.postmortem.contains("recall"));

    let no_junk = eval_report(&[relevant(true, false)]);
    assert_eq!(no_junk.fpr, None);
    assert!(!no_junk.bars_met);
    assert!(no_junk.postmortem.contains("irrelevant"));

    let empty = eval_report(&[]);
    assert_eq!(empty.judged, 0);
    assert_eq!(empty.precision, None);
    assert_eq!(empty.recall, None);
    assert_eq!(empty.fpr, None);
    assert!(!empty.bars_met);
    assert!(empty.postmortem.contains("no cases"));
}

#[test]
#[ignore = "red battery: fails until the enforcing tree exists, then passes only on the calibrated configuration"]
fn decision_eval_enforcement_battery_live_only() {
    panic!("requires ladder, gate, and earned thresholds; see the calibration milestone");
}
