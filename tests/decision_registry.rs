//! Registry mechanics: fail-closed authorize, canary, promotion.

use codanna::config::Settings;
use codanna::decision::{
    AuditRecord, CalibrationReport, CanaryOutcome, DecideBackend, DecisionFault, DecisionPoint,
    JudgeOutput, PointAuthority, ScoreVerdict, authorize_gate, fingerprint_for, goldens_hash,
    load_goldens, load_registry, model_fingerprint, probe_canary, promote_entry, registry_path,
    run_report,
};
use fluent_decision::decision::{
    CalibrationRegistry, CalibrationStatus, CorpusProvenance, GateReport, RegistryEntry,
    ThresholdSet, authorize, authorize_advisory, authorize_pinned,
};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn lock() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn verdict(label: &str, confidence: f32) -> ScoreVerdict {
    ScoreVerdict {
        label: label.to_string(),
        confidence,
        distribution: vec![(label.to_string(), confidence)],
    }
}

fn audit() -> AuditRecord {
    AuditRecord {
        call_id: 1,
        model: "decision".to_string(),
        host: "stub".to_string(),
        request_bytes: 0,
        response_bytes: 0,
        point: "recall.relevance".to_string(),
        spec_version: 1,
        model_fingerprint: model_fingerprint("decision"),
    }
}

/// Judges golden-correct at high confidence.
struct Golden {
    map: std::collections::HashMap<String, (String, f32)>,
}

impl Golden {
    fn scripted() -> Self {
        let goldens = load_goldens().unwrap();
        let mut map = std::collections::HashMap::new();
        for pair in &goldens.pairs {
            let (label, confidence) = match pair.expected {
                codanna::decision::Expected::Relevant => ("relevant", 0.93),
                codanna::decision::Expected::Irrelevant => ("irrelevant", 0.91),
            };
            map.insert(pair.excerpt.clone(), (label.to_string(), confidence));
        }
        Self { map }
    }
}

impl DecideBackend for Golden {
    fn judge(&self, _state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        Ok(JudgeOutput {
            verdicts: excerpts
                .iter()
                .map(|e| {
                    let (label, confidence) = self
                        .map
                        .get(e)
                        .cloned()
                        .unwrap_or_else(|| panic!("golden excerpt without script: {e:?}"));
                    verdict(&label, confidence)
                })
                .collect(),
            audit: audit(),
        })
    }
    fn backend_name(&self) -> &'static str {
        "script"
    }
}

struct Down;

impl DecideBackend for Down {
    fn judge(&self, _state: &str, _excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        Err(DecisionFault::Unavailable("down".to_string()))
    }
    fn backend_name(&self) -> &'static str {
        "remote"
    }
}

fn passing_entry() -> RegistryEntry {
    RegistryEntry {
        point: "recall.relevance".to_string(),
        model_fingerprint: fingerprint_for("decision"),
        question_version: 1,
        thresholds: ThresholdSet {
            act: 0.75,
            review: 0.45,
        },
        gate: GateReport {
            threshold: 0.75,
            precision: 0.95,
            recall: 1.0,
            fpr: 0.02,
            support: 10,
            control_fires: 0,
            passed: true,
            date: "goldens-v1".to_string(),
        },
        provenance: CorpusProvenance {
            source: "test".to_string(),
            labeller: "test".to_string(),
            date: "goldens-v1".to_string(),
            dataset: goldens_hash(),
        },
        dataset: goldens_hash(),
    }
}

fn registry_with(entry: RegistryEntry) -> CalibrationRegistry {
    let mut registry = CalibrationRegistry::empty();
    registry.upsert(entry);
    registry
}

#[test]
fn authorize_triple_fails_closed() {
    let _g = lock();
    let registry = registry_with(passing_entry());
    // Unknown triple: nothing earned, shadow only.
    assert!(authorize(&CalibrationRegistry::empty(), "recall.relevance", "fp", 1).is_shadow_only());
    // Fingerprint mismatch: a new model re-earns, never inherits.
    assert!(
        authorize(&registry, "recall.relevance", "other-fp", 1).is_shadow_only(),
        "model swap must re-earn"
    );
    // Version bump: a new prompt re-earns, never inherits.
    assert!(
        authorize(
            &registry,
            "recall.relevance",
            &fingerprint_for("decision"),
            2
        )
        .is_shadow_only(),
        "prompt bump must re-earn"
    );
    // Exact triple authorizes with the earned thresholds.
    match authorize(
        &registry,
        "recall.relevance",
        &fingerprint_for("decision"),
        1,
    ) {
        CalibrationStatus::Calibrated(thresholds) => {
            assert!((thresholds.act - 0.75).abs() < 1e-9);
        }
        other => panic!("triple must authorize, got {other:?}"),
    }
    // Advisory narrows the grant on the same evidence bar.
    assert!(
        authorize_advisory(
            &registry,
            "recall.relevance",
            &fingerprint_for("decision"),
            1
        )
        .is_advisory()
    );
    // Dataset rotation reverts to measuring until recalibrated.
    assert!(
        authorize_pinned(
            &registry,
            "recall.relevance",
            &fingerprint_for("decision"),
            1,
            &goldens_hash()
        )
        .is_calibrated()
    );
    assert!(
        authorize_pinned(
            &registry,
            "recall.relevance",
            &fingerprint_for("decision"),
            1,
            "rotated"
        )
        .is_shadow_only()
    );
}

#[test]
fn registry_round_trips_through_its_file() {
    let _g = lock();
    let dir = tempfile::tempdir().unwrap();
    let settings = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        index_path: std::path::PathBuf::from("idx/index"),
        ..Default::default()
    };
    let path = registry_path(&settings);
    assert_eq!(path, dir.path().join("idx").join("decision-registry.json"));
    // Nothing promoted yet: no registry beside the index.
    assert!(load_registry(&settings).is_none());
    let registry = registry_with(passing_entry());
    registry.save(&path).unwrap();
    // Never inside the index dir itself.
    assert!(!path.starts_with(dir.path().join("idx").join("index")));
    let loaded = load_registry(&settings).expect("promoted registry loads");
    assert!(
        authorize(&loaded, "recall.relevance", &fingerprint_for("decision"), 1).is_calibrated()
    );
}

fn canary_stub_with(
    a_label: &'static str,
    a_masses: (f64, f64),
    y_label: &'static str,
    y_masses: (f64, f64),
    requests: usize,
) -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for stream in listener.incoming().take(requests) {
            let mut stream = stream.unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let mut expected: Option<usize> = None;
            while expected.is_none_or(|t| raw.len() < t) {
                let n = stream.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if expected.is_none() {
                    if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..end]).to_ascii_lowercase();
                        let length = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:"))
                            .map_or(0, |v| v.trim().parse::<usize>().unwrap_or(0));
                        expected = Some(end + 4 + length);
                    }
                }
            }
            let payload = serde_json::json!({"answers": {
                "q1": {"type": "choice", "choice": a_label, "probabilities": {"A": a_masses.0, "B": a_masses.1}},
                "q2": {"type": "choice", "choice": y_label, "probabilities": {"Yes": y_masses.0, "No": y_masses.1}},
            }})
            .to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    format!("http://{addr}")
}

fn canary_stub(green: bool, requests: usize) -> String {
    if green {
        canary_stub_with("A", (0.98, 0.02), "Yes", (0.97, 0.03), requests)
    } else {
        canary_stub_with("B", (0.10, 0.90), "No", (0.05, 0.95), requests)
    }
}

#[test]
fn canary_green_and_drift_and_unreachable() {
    let _g = lock();
    let good = canary_stub(true, 1);
    let outcome = probe_canary(&good, "decision", 2000);
    assert!(
        outcome.green,
        "golden canary verifies: {:?}",
        outcome.drifts
    );
    assert!(outcome.drifts.is_empty());

    let drifted = canary_stub(false, 1);
    let outcome = probe_canary(&drifted, "decision", 2000);
    assert!(!outcome.green);
    assert!(!outcome.drifts.is_empty(), "drift names its case");

    let outcome = probe_canary("http://127.0.0.1:9", "decision", 500);
    assert!(!outcome.green, "refused endpoint fails closed");
    assert!(!outcome.drifts.is_empty());
}

#[test]
fn canary_profile_pins_calibrated_model_baseline() {
    let _g = lock();
    let baseline = canary_stub_with(
        "A",
        (0.7213407596499131, 0.2786592403500868),
        "Yes",
        (0.5304754684767142, 0.4695245315232858),
        1,
    );
    let outcome = probe_canary(&baseline, "liquidai/d1-omni-2b", 2000);
    assert!(
        outcome.green,
        "frozen profile baseline verifies: {:?}",
        outcome.drifts
    );
    assert!(outcome.drifts.is_empty());
    let drifted = canary_stub(false, 1);
    let outcome = probe_canary(&drifted, "liquidai/d1-omni-2b", 2000);
    assert!(!outcome.green, "profile drift still closes the gate loudly");
    assert!(!outcome.drifts.is_empty());
    // Models without a profile keep the shared suite unchanged.
    let shared = canary_stub(true, 1);
    assert!(probe_canary(&shared, "decision", 2000).green);
}

#[test]
fn authorized_gate_pins_point_triple_and_thresholds() {
    let _g = lock();
    let registry = registry_with(passing_entry());
    let authority = authorize_gate(
        Some(&registry),
        DecisionPoint::RecallRelevance,
        1,
        &fingerprint_for("decision"),
    )
    .expect("passing pinned entry authorizes");
    assert_eq!(authority.point, DecisionPoint::RecallRelevance);
    assert!((authority.act - 0.75).abs() < f32::EPSILON);
    assert!((authority.review - 0.45).abs() < f32::EPSILON);
    let distribution = vec![
        ("relevant".to_string(), 0.95),
        ("partial".to_string(), 0.03),
        ("irrelevant".to_string(), 0.02),
    ];
    let strong = fluent_decision::decision::Decision::from_distribution(
        "relevant",
        distribution.clone(),
        "decision".to_string(),
        1,
        0,
        false,
    )
    .unwrap()
    .with_question_id("recall.relevance");
    assert!(authority.gate.authorizes(&strong));
    let weak = fluent_decision::decision::Decision::from_distribution(
        "relevant",
        vec![
            ("relevant".to_string(), 0.60),
            ("partial".to_string(), 0.25),
            ("irrelevant".to_string(), 0.15),
        ],
        "decision".to_string(),
        1,
        0,
        false,
    )
    .unwrap()
    .with_question_id("recall.relevance");
    assert!(!authority.gate.authorizes(&weak));
    // Missing registry, wrong fingerprint, wrong version, and unpinned
    // dataset all fail closed to shadow.
    assert!(
        authorize_gate(
            None,
            DecisionPoint::RecallRelevance,
            1,
            &fingerprint_for("decision")
        )
        .is_none()
    );
    assert!(
        authorize_gate(
            Some(&registry),
            DecisionPoint::RecallRelevance,
            1,
            &fingerprint_for("other")
        )
        .is_none()
    );
    assert!(
        authorize_gate(
            Some(&registry),
            DecisionPoint::RecallRelevance,
            2,
            &fingerprint_for("decision")
        )
        .is_none()
    );
    let mut unpinned = registry.clone();
    unpinned.entries[0].dataset = "rotated".to_string();
    assert!(
        authorize_gate(
            Some(&unpinned),
            DecisionPoint::RecallRelevance,
            1,
            &fingerprint_for("decision")
        )
        .is_none()
    );
    let _: Option<PointAuthority> = Some(authority);
}

fn golden_report() -> CalibrationReport {
    run_report(
        &load_goldens().unwrap(),
        &Golden::scripted(),
        "script",
        "decision",
    )
}

fn green_canary() -> CanaryOutcome {
    CanaryOutcome {
        green: true,
        drifts: Vec::new(),
    }
}

#[test]
fn sweep_battery_holds_bars_with_control_silence() {
    let _g = lock();
    let report = golden_report();
    assert!(
        report.bars_met,
        "scripted-correct must earn: {}",
        report.postmortem
    );
    assert!(report.selected.is_some(), "a pair selected");
    assert!(report.control_drops == 0);
    // Determinism: rerun byte-identical sans timings (excluded by shape).
    let again = golden_report();
    assert_eq!(report.stable_json(), again.stable_json());
}

#[test]
fn promotion_assembles_an_authorized_entry() {
    let _g = lock();
    let report = golden_report();
    let entry = promote_entry(&report, &fingerprint_for("decision"), &green_canary(), 1).unwrap();
    assert_eq!(entry.point, "recall.relevance");
    assert_eq!(entry.question_version, 1);
    assert_eq!(entry.model_fingerprint, fingerprint_for("decision"));
    assert_eq!(entry.dataset, goldens_hash());
    assert!(entry.gate.passed);
    let selected = report.selected.clone().unwrap();
    assert!((entry.thresholds.act - f64::from(selected.act)).abs() < 1e-12);
    // Determinism: same inputs assemble byte-identical entries.
    let again = promote_entry(&report, &fingerprint_for("decision"), &green_canary(), 1).unwrap();
    assert_eq!(
        serde_json::to_string(&entry).unwrap(),
        serde_json::to_string(&again).unwrap()
    );
    // The assembled entry authorizes its own triple, pinned and unpinned.
    let registry = registry_with(entry);
    assert!(
        authorize(
            &registry,
            "recall.relevance",
            &fingerprint_for("decision"),
            1
        )
        .is_calibrated()
    );
    assert!(
        authorize_pinned(
            &registry,
            "recall.relevance",
            &fingerprint_for("decision"),
            1,
            &goldens_hash()
        )
        .is_calibrated()
    );
}

#[test]
fn promotion_fails_closed_without_bars_or_canary() {
    let _g = lock();
    let down = run_report(&load_goldens().unwrap(), &Down, "remote", "decision");
    assert!(!down.bars_met);
    let err = promote_entry(&down, "fp", &green_canary(), 1).expect_err("unmet bars");
    assert!(err.contains("bars unmet"), "{err}");
    // Red canary blocks an earned report all the same.
    let report = golden_report();
    let red = CanaryOutcome {
        green: false,
        drifts: vec!["forced-a: drift".to_string()],
    };
    let err =
        promote_entry(&report, &fingerprint_for("decision"), &red, 1).expect_err("red canary");
    assert!(err.contains("canary"), "{err}");
}

#[test]
fn promote_flag_parses_on_the_benchmark_command() {
    let _g = lock();
    use clap::Parser;
    use codanna::cli::args::Commands;
    #[derive(clap::Parser)]
    struct Probe {
        #[command(subcommand)]
        command: Commands,
    }
    let probe = Probe::try_parse_from(["codanna", "benchmark", "--decision-report", "--promote"])
        .expect("flag parses");
    match probe.command {
        Commands::Benchmark {
            decision_report,
            promote,
            ..
        } => {
            assert!(decision_report);
            assert!(promote);
        }
        _ => panic!("benchmark subcommand"),
    }
}

#[test]
fn choice_promotion_pins_choice_battery_and_fails_closed() {
    let _g = lock();
    use codanna::decision::{
        choice_battery_hash, load_choice_goldens, promote_choice_entry, sweep_choice_report,
    };
    let goldens = load_choice_goldens().expect("choice battery parses");
    let observed: Vec<Option<(usize, f32)>> = goldens
        .cases
        .iter()
        .map(|case| Some((case.acceptable[0], 0.95)))
        .collect();
    let report = sweep_choice_report(&goldens, &observed, "scripted", "decision");
    let entry = promote_choice_entry(
        DecisionPoint::RecallRerank,
        &report,
        &fingerprint_for("decision"),
        &green_canary(),
    )
    .expect("earned choice promotes");
    assert_eq!(entry.point, "recall.rerank");
    assert_eq!(entry.dataset, choice_battery_hash());
    assert_eq!(entry.gate.precision, 1.0, "target top-1 over target cases");
    assert_eq!(entry.gate.recall, 1.0, "target top-1 over target cases");
    assert_eq!(entry.gate.control_fires, 0);
    let registry = registry_with(entry);
    let authority = authorize_gate(
        Some(&registry),
        DecisionPoint::RecallRerank,
        1,
        &fingerprint_for("decision"),
    )
    .expect("earned choice gate authorizes its own triple");
    assert_eq!(authority.point, DecisionPoint::RecallRerank);
    // Sibling point and non-choice points cannot borrow the entry.
    assert!(
        authorize_gate(
            Some(&registry),
            DecisionPoint::SteerDisambiguate,
            1,
            &fingerprint_for("decision")
        )
        .is_none()
    );
    assert!(
        promote_choice_entry(
            DecisionPoint::TriageClass,
            &report,
            &fingerprint_for("decision"),
            &green_canary()
        )
        .is_err()
    );
    // Red canary and unmet bars fail closed.
    let red = CanaryOutcome {
        green: false,
        drifts: vec!["forced-a: drift".to_string()],
    };
    assert!(
        promote_choice_entry(
            DecisionPoint::RecallRerank,
            &report,
            &fingerprint_for("decision"),
            &red
        )
        .is_err()
    );
    let missing: Vec<Option<(usize, f32)>> = vec![None; goldens.cases.len()];
    let empty = sweep_choice_report(&goldens, &missing, "scripted", "decision");
    assert!(
        promote_choice_entry(
            DecisionPoint::RecallRerank,
            &empty,
            &fingerprint_for("decision"),
            &green_canary()
        )
        .is_err()
    );
}

#[test]
fn choice_report_flag_parses_on_the_benchmark_command() {
    let _g = lock();
    use clap::Parser;
    use codanna::cli::args::Commands;
    #[derive(clap::Parser)]
    struct Probe {
        #[command(subcommand)]
        command: Commands,
    }
    let probe = Probe::try_parse_from([
        "codanna",
        "benchmark",
        "--choice-report",
        "--by-spec",
        "--promote",
    ])
    .expect("choice report flags parse");
    match probe.command {
        Commands::Benchmark {
            choice_report,
            by_spec,
            promote,
            ..
        } => {
            assert!(choice_report);
            assert!(by_spec);
            assert!(promote);
        }
        _ => panic!("benchmark subcommand"),
    }
}
