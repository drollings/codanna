use codanna::config::Settings;
use codanna::decision::{
    AuditRecord, BASELINE_RECALL, Control, DecideBackend, DecisionFault, Expected, JudgeOutput,
    load_goldens, run_report, should_gate_query, sweep_candidates,
};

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

struct ScriptedVerdicts;

impl DecideBackend for ScriptedVerdicts {
    fn judge(&self, _state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        use codanna::decision::{ScoreVerdict, model_fingerprint};
        let verdicts = excerpts
            .iter()
            .map(|excerpt| match excerpt.as_str() {
                "RELEVANT_EXCERPT" => ScoreVerdict {
                    label: "relevant".to_string(),
                    confidence: 0.95,
                    distribution: vec![("relevant".to_string(), 0.95)],
                },
                "IRRELEVANT_EXCERPT" => ScoreVerdict {
                    label: "irrelevant".to_string(),
                    confidence: 0.80,
                    distribution: vec![("irrelevant".to_string(), 0.80)],
                },
                other => panic!("unexpected scripted excerpt: {other:?}"),
            })
            .collect();
        Ok(JudgeOutput {
            verdicts,
            audit: AuditRecord {
                call_id: 1,
                model: "decision".to_string(),
                host: "scripted".to_string(),
                request_bytes: 0,
                response_bytes: 0,
                point: "recall.relevance".to_string(),
                spec_version: 1,
                model_fingerprint: model_fingerprint("decision"),
            },
        })
    }

    fn backend_name(&self) -> &'static str {
        "scripted"
    }
}

#[test]
fn decision_calibration_report_math_selects_on_scripted_verdicts() {
    use codanna::decision::{Control, Expected, GoldenPair, GoldenSet};
    let goldens = GoldenSet {
        version: 1,
        pairs: vec![
            GoldenPair {
                id: "exact-control".to_string(),
                query: "symbol_id:1".to_string(),
                excerpt: "EXACT_CONTROL".to_string(),
                expected: Expected::Relevant,
                control: Some(Control::Exact),
            },
            GoldenPair {
                id: "relevant".to_string(),
                query: "where is the answer".to_string(),
                excerpt: "RELEVANT_EXCERPT".to_string(),
                expected: Expected::Relevant,
                control: None,
            },
            GoldenPair {
                id: "irrelevant".to_string(),
                query: "where is the answer".to_string(),
                excerpt: "IRRELEVANT_EXCERPT".to_string(),
                expected: Expected::Irrelevant,
                control: None,
            },
        ],
    };
    let report = run_report(&goldens, &ScriptedVerdicts, "scripted", "decision");
    assert_eq!(
        report.attempted, 2,
        "exact control is structurally bypassed"
    );
    assert_eq!(report.judged, 2);
    assert_eq!(report.candidates.len(), 9);
    assert_eq!(report.control_drops, 0);
    assert!(
        report.bars_met,
        "scripted relevant+silent control+junk drop earns"
    );
    let selected = report.selected.as_ref().expect("a pair selected");
    assert!(selected.review <= selected.act);
    let row = report
        .candidates
        .iter()
        .find(|r| (r.act, r.review) == (selected.act, selected.review))
        .expect("selected row present");
    assert_eq!(row.precision, Some(1.0));
    assert_eq!(row.recall, Some(1.0));
    assert_eq!(row.dropped_irrelevant, 1);
    assert_eq!(row.served_total, 1);
    assert!(report.postmortem.is_empty());
    assert_eq!(report.spec_split()["recall.relevance@v1"]["bars_met"], true);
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

#[test]
fn choice_battery_is_frozen_with_controls_and_improves_top1() {
    use codanna::decision::{load_choice_goldens, sweep_choice_report};
    let goldens = load_choice_goldens().expect("choice battery parses");
    assert!(goldens.cases.len() >= 8);
    assert!(goldens.cases.iter().any(|c| c.control));
    assert!(goldens.cases.iter().any(|c| !c.control));
    // Synthetic oracle: each case's first acceptable winner at high confidence.
    let observed: Vec<Option<(usize, f32)>> = goldens
        .cases
        .iter()
        .map(|case| Some((case.acceptable[0], 0.95)))
        .collect();
    let report = sweep_choice_report(&goldens, &observed, "scripted", "decision");
    assert!(report.bars_met, "{}", report.postmortem);
    let selected = report.selected.as_ref().expect("act selected");
    assert_eq!(selected.act, 0.4, "first passing ascending act bracket");
    assert!(selected.review <= selected.act);
    assert!(report.candidates.iter().all(|row| row.harmful_floats == 0));
    assert!(report.candidates.iter().all(|row| row.control_fires == 0));
    let winning = report
        .candidates
        .iter()
        .find(|row| row.act == selected.act)
        .unwrap();
    assert!(winning.top1 > winning.baseline_top1);
    assert!(winning.helpful_floats > 0);
    // Flipping a control's acceptable first row to an unacceptable winner
    // fails closed at every act bar.
    let mut bad = observed.clone();
    let control_index = goldens
        .cases
        .iter()
        .position(|case| case.control)
        .expect("control case");
    let control = &goldens.cases[control_index];
    let bad_position = (0..control.excerpts.len())
        .find(|index| !control.acceptable.contains(index))
        .expect("control has a non-acceptable position");
    bad[control_index] = Some((bad_position, 0.99));
    let rejected = sweep_choice_report(&goldens, &bad, "scripted", "decision");
    assert!(!rejected.bars_met);
    assert!(rejected.selected.is_none());
    // Missing verdicts fail closed too.
    let missing: Vec<Option<(usize, f32)>> = vec![None; goldens.cases.len()];
    let rejected = sweep_choice_report(&goldens, &missing, "scripted", "decision");
    assert!(!rejected.bars_met);
}
