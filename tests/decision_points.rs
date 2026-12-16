//! Calibration hooks: audit triple, per-version tallies, `--by-spec`.

use codanna::config::{DecisionModelConfig, Settings};
use codanna::decision::{
    AuditRecord, DecideBackend, DecisionFault, DecisionPoint, JudgeOutput, LocalDecideBackend,
    LocalRunner, PackedRow, ScoreVerdict, decision_filter, load_goldens, model_fingerprint,
    run_report, tally_line,
};
use std::sync::{Mutex, MutexGuard};

static SERIAL: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn verdict(label: &str) -> ScoreVerdict {
    ScoreVerdict {
        label: label.to_string(),
        confidence: 0.9,
        distribution: vec![(label.to_string(), 0.9)],
    }
}

/// Fixed runner replaying one label per packed question slot.
struct ReplayRunner {
    label: String,
}

impl LocalRunner for ReplayRunner {
    fn run_rows(&self, rows: &[PackedRow]) -> Result<Vec<ScoreVerdict>, DecisionFault> {
        let count: usize = rows.iter().map(|r| r.questions.len()).sum();
        Ok((0..count).map(|_| verdict(&self.label)).collect())
    }
}

#[test]
fn audit_triple_rides_every_judged_call() {
    let _g = lock();
    let backend = LocalDecideBackend::with_runner(
        "stub-model",
        "decision",
        2000,
        std::sync::Arc::new(ReplayRunner {
            label: "relevant".to_string(),
        }),
    );
    let out = backend.judge("state", &["excerpt".to_string()]).unwrap();
    assert_eq!(out.audit.point, "recall.relevance");
    assert_eq!(out.audit.spec_version, 1);
    assert_eq!(out.audit.model_fingerprint, model_fingerprint("decision"));

    // Empty batches carry the triple too: nothing judged, provenance kept.
    let out = backend.judge("state", &[]).unwrap();
    assert!(out.verdicts.is_empty());
    assert_eq!(out.audit.point, "recall.relevance");
    assert_eq!(out.audit.spec_version, 1);

    // The point override attributes to the triage spec instead.
    let triage = LocalDecideBackend::with_runner(
        "stub-model",
        "decision",
        2000,
        std::sync::Arc::new(ReplayRunner {
            label: "relevant".to_string(),
        }),
    )
    .with_point(DecisionPoint::TriageClass);
    let out = triage.judge("codes: E0", &["class".to_string()]).unwrap();
    assert_eq!(out.audit.point, "triage.class");
    assert_eq!(out.audit.spec_version, 1);
}

#[test]
fn fingerprint_names_only_the_model_string() {
    let _g = lock();
    assert_eq!(model_fingerprint("decision"), model_fingerprint("decision"));
    assert_ne!(model_fingerprint("decision"), model_fingerprint("other"));
    // Config-only changes (caps, timeouts) never move the fingerprint:
    // same model string through different backend shapes agrees.
    let a = LocalDecideBackend::with_runner(
        "m",
        "decision",
        1000,
        std::sync::Arc::new(ReplayRunner {
            label: "relevant".to_string(),
        }),
    );
    let b = LocalDecideBackend::with_runner(
        "m",
        "decision",
        4000,
        std::sync::Arc::new(ReplayRunner {
            label: "relevant".to_string(),
        }),
    );
    let oa = a.judge("s", &["e".to_string()]).unwrap();
    let ob = b.judge("s", &["e".to_string()]).unwrap();
    assert_eq!(oa.audit.model_fingerprint, ob.audit.model_fingerprint);
}

/// Scripted judge stamping an arbitrary triple (future spec versions).
struct Stamped {
    label: String,
    point: String,
    version: u64,
}

impl DecideBackend for Stamped {
    fn judge(&self, _state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        Ok(JudgeOutput {
            verdicts: excerpts.iter().map(|_| verdict(&self.label)).collect(),
            audit: AuditRecord {
                call_id: 1,
                model: "stub".to_string(),
                host: "stub".to_string(),
                request_bytes: 0,
                response_bytes: 0,
                point: self.point.clone(),
                spec_version: self.version,
                model_fingerprint: model_fingerprint("stub"),
            },
        })
    }
    fn backend_name(&self) -> &'static str {
        "stub"
    }
}

fn shadow_config() -> DecisionModelConfig {
    DecisionModelConfig::default()
}

#[test]
fn tallies_partition_by_point_and_version_with_identical_bytes() {
    let _g = lock();
    let excerpts = vec!["fn f() {}".to_string(), "fn g() {}".to_string()];
    let v1 = Stamped {
        label: "relevant".into(),
        point: "recall.relevance".into(),
        version: 1,
    };
    let v2 = Stamped {
        label: "relevant".into(),
        point: "recall.relevance".into(),
        version: 2,
    };
    let triage = Stamped {
        label: "relevant".into(),
        point: "triage.class".into(),
        version: 1,
    };
    let d1 = decision_filter(&v1, &shadow_config(), "s", &excerpts);
    let d2 = decision_filter(&v2, &shadow_config(), "s", &excerpts);
    let d3 = decision_filter(&triage, &shadow_config(), "s", &excerpts);
    assert_eq!(d1.spec_version, 1);
    assert_eq!(d2.spec_version, 2);
    assert_eq!(d3.point, "triage.class");
    // Provenance never moves served bytes: identical verdicts, identical rows.
    assert_eq!(d1.actions, d2.actions);
    assert_eq!(d1.actions, d3.actions);
    assert_eq!(
        (d1.kept, d1.demoted, d1.dropped),
        (d2.kept, d2.demoted, d2.dropped)
    );
}

#[test]
fn debug_stages_carry_the_audit_triple_per_version() {
    let _g = lock();
    use std::fmt;
    use std::sync::{Mutex, MutexGuard};
    use tracing::field::{Field, Visit};
    use tracing_subscriber::layer::{Context, SubscriberExt};
    use tracing_subscriber::util::SubscriberInitExt;

    static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());
    struct Capture;
    struct Msg(Option<String>);
    impl Visit for Msg {
        fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
            if field.name() == "message" {
                self.0 = Some(format!("{value:?}"));
            }
        }
    }
    impl<S> tracing_subscriber::Layer<S> for Capture
    where
        S: tracing::Subscriber,
    {
        fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
            if event.metadata().target() != "decision" {
                return;
            }
            let mut visitor = Msg(None);
            event.record(&mut visitor);
            if let Some(line) = visitor.0 {
                LINES.lock().unwrap().push(line);
            }
        }
    }

    let _guard = tracing_subscriber::registry().with(Capture).set_default();
    let excerpts = vec!["fn f() {}".to_string()];
    let v1 = Stamped {
        label: "relevant".into(),
        point: "recall.relevance".into(),
        version: 1,
    };
    let v2 = Stamped {
        label: "relevant".into(),
        point: "recall.relevance".into(),
        version: 2,
    };
    decision_filter(&v1, &shadow_config(), "s", &excerpts);
    decision_filter(&v2, &shadow_config(), "s", &excerpts);
    let lines: MutexGuard<'_, Vec<String>> = LINES.lock().unwrap();
    let ours: Vec<&String> = lines
        .iter()
        .filter(|l| l.contains("spec_version="))
        .collect();
    assert!(
        ours.len() >= 2,
        "expected two decision tallies, got {lines:?}"
    );
    let (first, second) = (ours[ours.len() - 2], ours[ours.len() - 1]);
    assert!(first.contains("spec_version=1"), "v1 tallied: {first}");
    assert!(second.contains("spec_version=2"), "v2 tallied: {second}");
    assert!(first.contains("point=recall.relevance"));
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

#[test]
fn tally_line_pins_the_partition_key_shape() {
    let _g = lock();
    let audit = AuditRecord {
        call_id: 7,
        model: "decision".to_string(),
        host: "127.0.0.1".to_string(),
        request_bytes: 10,
        response_bytes: 20,
        point: "recall.relevance".to_string(),
        spec_version: 2,
        model_fingerprint: model_fingerprint("decision"),
    };
    let line = tally_line("remote", &audit, 2, 2, 1, 1, 0, 0, Some(0.9), "remote");
    assert!(line.contains("point=recall.relevance"), "{line}");
    assert!(line.contains("spec_version=2"), "{line}");
    assert!(line.contains(&format!("fingerprint={}", model_fingerprint("decision"))));
    assert!(line.contains("kept=1"), "{line}");
}

#[test]
fn by_spec_split_partitions_the_report() {
    let _g = lock();
    let goldens = load_goldens().unwrap();
    let report = run_report(&goldens, &Down, "remote", "decision");
    assert_eq!(report.judged, 0);
    let split = report.spec_split();
    let entry = &split["recall.relevance@v1"];
    assert!(entry.is_object(), "split carries the recall point: {split}");
    assert_eq!(entry["judged"], 0);
    assert_eq!(entry["attempted"], report.attempted);
    assert_eq!(entry["backend"], "remote");
}

#[test]
fn by_spec_flag_parses_on_the_benchmark_command() {
    let _g = lock();
    use clap::Parser;
    use codanna::cli::args::Commands;
    #[derive(clap::Parser)]
    struct Probe {
        #[command(subcommand)]
        command: Commands,
    }
    let probe = Probe::try_parse_from(["codanna", "benchmark", "--decision-report", "--by-spec"])
        .expect("flag parses");
    match probe.command {
        Commands::Benchmark {
            decision_report,
            by_spec,
            ..
        } => {
            assert!(decision_report);
            assert!(by_spec);
        }
        _ => panic!("benchmark subcommand"),
    }
    let _ = Settings::default();
}
