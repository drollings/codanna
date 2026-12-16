//! Factory pins: one constructor per role, probe faults, twin harness.

use codanna::config::Settings;
use codanna::decision::{
    AuditRecord, DecideBackend, DecisionFault, JudgeOutput, ModelRole, ProbeOutcome, ScoreVerdict,
    backend_for, backend_for_selection, decision_selection, load_goldens, probe_decision,
    twin_agreement,
};

fn settings_with(
    enabled: bool,
    backend: &str,
    base_url: &str,
    local_model: &str,
    model: &str,
) -> Settings {
    let mut settings = Settings::default();
    settings.models.decision.enabled = enabled;
    settings.models.decision.backend = backend.to_string();
    settings.models.decision.base_url = base_url.to_string();
    settings.models.decision.local_model = local_model.to_string();
    settings.models.decision.model = model.to_string();
    settings
}

#[test]
fn factory_selection_matrix_matches_legacy_rule() {
    // Auto prefers local when a model path exists, else remote.
    let both = settings_with(true, "auto", "http://127.0.0.1:8100", "/models/d", "m");
    assert_eq!(decision_selection(&both), Some("local"));
    assert_eq!(
        backend_for(ModelRole::Decision, &both).unwrap().kind(),
        "local"
    );

    let remote_only = settings_with(true, "auto", "http://127.0.0.1:8100", "", "m");
    assert_eq!(decision_selection(&remote_only), Some("remote"));
    assert_eq!(
        backend_for(ModelRole::Decision, &remote_only)
            .unwrap()
            .kind(),
        "remote"
    );

    let neither = settings_with(true, "auto", "", "", "m");
    assert_eq!(decision_selection(&neither), None);
    assert!(backend_for(ModelRole::Decision, &neither).is_none());

    // Explicit legs win regardless of the other being set.
    let local = settings_with(true, "local", "http://127.0.0.1:8100", "", "m");
    assert_eq!(
        backend_for(ModelRole::Decision, &local).unwrap().kind(),
        "local"
    );
    let remote = settings_with(true, "remote", "", "/models/d", "m");
    assert_eq!(
        backend_for(ModelRole::Decision, &remote).unwrap().kind(),
        "remote"
    );

    // Unknown backend resolves to unconfigured, never panics.
    let weird = settings_with(true, "quantum", "http://127.0.0.1:8100", "", "m");
    assert_eq!(decision_selection(&weird), None);
    assert!(backend_for(ModelRole::Decision, &weird).is_none());

    // Roles without a judge construction path resolve to none.
    assert!(backend_for(ModelRole::Chat, &both).is_none());
    assert!(backend_for(ModelRole::Embedding, &both).is_none());
}

#[test]
fn factory_role_records_and_names() {
    let settings = Settings::default();
    assert_eq!(ModelRole::Chat.as_str(), "chat");
    assert_eq!(ModelRole::Decision.as_str(), "decision");
    assert_eq!(ModelRole::Embedding.as_str(), "embedding");
    assert_eq!(settings.models.decision.model, "decision");
    assert!(settings.models.embedding.base_url.is_empty());
}

#[test]
fn factory_selection_uses_resolved_models_record() {
    // New-style-only config (no legacy keys anywhere) enables the
    // remote leg: the record, not the alias, decides.
    let mut settings = Settings::default();
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "auto".to_string();
    settings.models.decision.base_url = "http://127.0.0.1:8100".to_string();
    assert_eq!(decision_selection(&settings), Some("remote"));
    assert_eq!(
        backend_for(ModelRole::Decision, &settings).unwrap().kind(),
        "remote"
    );
    // Nothing configured anywhere stays unconfigured.
    let settings = Settings::default();
    assert_eq!(decision_selection(&settings), None);
    assert!(backend_for(ModelRole::Decision, &settings).is_none());
}

#[test]
fn probe_faults_stay_typed_never_panic() {
    // Disabled gate never probes.
    let off = settings_with(false, "remote", "http://127.0.0.1:8100", "", "m");
    assert_eq!(probe_decision(&off), None);

    // Closed loopback port probes unreachable, without dialing out.
    let closed = settings_with(true, "remote", "http://127.0.0.1:9", "", "m");
    match probe_decision(&closed) {
        Some(ProbeOutcome::Unreachable(_)) => {}
        other => panic!("closed port must probe unreachable, got {other:?}"),
    }

    // Missing local model probes unreachable, never panics.
    let missing = settings_with(true, "local", "", "/no/such/model", "m");
    match probe_decision(&missing) {
        Some(ProbeOutcome::Unreachable(_)) => {}
        other => panic!("missing model must probe unreachable, got {other:?}"),
    }
}

#[test]
fn probe_inactive_or_unconfigured_is_none() {
    // Invalid config is inactive: no probe, no dial, no panic.
    let mut invalid = settings_with(true, "remote", "http://127.0.0.1:9", "", "m");
    invalid.models.decision.timeout_ms = 0;
    assert_eq!(probe_decision(&invalid), None);
    // Unconfigured selection probes as none.
    let none = settings_with(true, "auto", "", "", "m");
    assert_eq!(probe_decision(&none), None);
    // A remote build failure would surface as unreachable (typed fault),
    // never as silent none; the constructor only fails on client build,
    // which valid inputs never trigger, so the live arm stays defensive.
}

/// Scripted judge replaying one label per row in order.
struct Replay {
    labels: Vec<String>,
    fail: bool,
}

impl DecideBackend for Replay {
    fn judge(&self, _state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        if self.fail {
            return Err(DecisionFault::Unavailable("scripted outage".to_string()));
        }
        assert_eq!(self.labels.len(), excerpts.len());
        Ok(JudgeOutput {
            verdicts: self
                .labels
                .iter()
                .map(|label| ScoreVerdict {
                    label: label.clone(),
                    confidence: 0.9,
                    distribution: vec![(label.clone(), 0.9)],
                })
                .collect(),
            audit: AuditRecord {
                call_id: 1,
                model: "script".to_string(),
                host: "script".to_string(),
                request_bytes: 0,
                response_bytes: 0,
                point: "recall.relevance".to_string(),
                spec_version: 1,
                model_fingerprint: codanna::decision::model_fingerprint("script"),
            },
        })
    }
    fn backend_name(&self) -> &'static str {
        "script"
    }
}

fn golden_rows() -> (String, Vec<String>, Vec<bool>) {
    let goldens = load_goldens().expect("frozen goldens load");
    let state = goldens.pairs[0].query.clone();
    let excerpts: Vec<String> = goldens.pairs.iter().map(|p| p.excerpt.clone()).collect();
    let controls: Vec<bool> = goldens.pairs.iter().map(|p| p.control.is_some()).collect();
    assert!(controls.iter().any(|c| *c), "goldens must carry controls");
    (state, excerpts, controls)
}

fn golden_labels() -> Vec<String> {
    load_goldens()
        .expect("frozen goldens load")
        .pairs
        .iter()
        .map(|p| match p.expected {
            codanna::decision::Expected::Relevant => "relevant".to_string(),
            codanna::decision::Expected::Irrelevant => "irrelevant".to_string(),
        })
        .collect()
}

#[test]
fn twin_agreement_green_on_frozen_goldens() {
    let (state, excerpts, controls) = golden_rows();
    let labels = golden_labels();
    let serving = Replay {
        labels: labels.clone(),
        fail: false,
    };
    let candidate = Replay {
        labels,
        fail: false,
    };
    let outcome = twin_agreement(&serving, &candidate, &state, &excerpts, &controls);
    assert!(!outcome.degraded);
    assert_eq!(outcome.agreed, outcome.rows);
    assert!(outcome.moves.is_empty());
    assert!(outcome.control_moves.is_empty(), "controls must never fire");
}

#[test]
fn twin_agreement_names_moves_and_detects_control_fires() {
    let (state, excerpts, controls) = golden_rows();
    let labels = golden_labels();
    // Flip a non-control row: the harness must name exactly that row.
    let plain: usize = controls.iter().position(|c| !c).expect("non-control row");
    let mut moved = labels.clone();
    moved[plain] = if moved[plain] == "relevant" {
        "irrelevant".to_string()
    } else {
        "relevant".to_string()
    };
    let outcome = twin_agreement(
        &Replay {
            labels,
            fail: false,
        },
        &Replay {
            labels: moved,
            fail: false,
        },
        &state,
        &excerpts,
        &controls,
    );
    assert!(!outcome.degraded);
    assert_eq!(outcome.moves, vec![plain]);
    assert!(outcome.control_moves.is_empty());

    // Flip a control row: detection must flag it, never hide it.
    let labels = golden_labels();
    let ctrl: usize = controls.iter().position(|c| *c).expect("control row");
    let mut moved = labels.clone();
    moved[ctrl] = if moved[ctrl] == "relevant" {
        "irrelevant".to_string()
    } else {
        "relevant".to_string()
    };
    let outcome = twin_agreement(
        &Replay {
            labels,
            fail: false,
        },
        &Replay {
            labels: moved,
            fail: false,
        },
        &state,
        &excerpts,
        &controls,
    );
    assert_eq!(outcome.control_moves, vec![ctrl]);
}

#[test]
fn twin_agreement_degrades_open_on_fault() {
    let (state, excerpts, controls) = golden_rows();
    let labels = golden_labels();
    let outcome = twin_agreement(
        &Replay {
            labels: labels.clone(),
            fail: false,
        },
        &Replay { labels, fail: true },
        &state,
        &excerpts,
        &controls,
    );
    assert!(outcome.degraded);
    assert!(outcome.moves.is_empty(), "degraded twin claims no moves");
    assert!(outcome.control_moves.is_empty());
}

#[test]
fn factory_is_the_only_backend_constructor() {
    // The three historical selection blocks are gone; the factory module
    // is the single home of backend construction.
    for path in [
        "src/indexing/facade.rs",
        "src/cli/commands/benchmark.rs",
        "src/cli/commands/fix.rs",
    ] {
        let source = std::fs::read_to_string(path).expect("source readable");
        assert!(
            !source.contains("DecideClient::new("),
            "{path} still constructs a client"
        );
        assert!(
            !source.contains("LocalDecideBackend::new("),
            "{path} still constructs a local backend"
        );
    }
    let factory = std::fs::read_to_string("src/decision/endpoints.rs").expect("factory readable");
    assert!(factory.contains("pub fn backend_for("));
    // Explicit-kind construction exists for the benchmark override path.
    let settings = settings_with(true, "auto", "http://127.0.0.1:8100", "", "m");
    assert!(backend_for_selection("remote", &settings).is_ok());
}
