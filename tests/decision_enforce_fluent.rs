//! Per-point enforcement: earned points judge, the rest hold.

use codanna::cli::commands::fix::{render_report_json, render_report_text, report_rows};
use codanna::config::DecisionModelConfig;
use codanna::decision::{
    AuditRecord, AuthOutcome, DecideBackend, DecisionFault, DecisionPoint, JudgeOutput, Ladder,
    LadderBackend, LadderCtx, RowKind, Rung, ScoreVerdict, authorize_point, decision_filter,
    effective_config, model_fingerprint, recall_ctx, recall_pair,
};
use codanna::maintain::{Escalation, WaveReport, triage_residual};
use fluent_decision::decision::{CalibrationRegistry, authorize};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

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
        point: "triage.class".to_string(),
        spec_version: 1,
        model_fingerprint: model_fingerprint("decision"),
    }
}

/// Counting judge with fixed labels.
struct Counting {
    labels: Vec<(String, f32)>,
    sends: AtomicUsize,
}

impl DecideBackend for Counting {
    fn judge(&self, _state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        self.sends.fetch_add(1, Ordering::SeqCst);
        Ok(JudgeOutput {
            verdicts: self
                .labels
                .iter()
                .take(excerpts.len())
                .map(|(l, c)| verdict(l, *c))
                .collect(),
            audit: audit(),
        })
    }
    fn backend_name(&self) -> &'static str {
        "script"
    }
}

fn authorized() -> AuthOutcome {
    AuthOutcome::Authorized {
        act: 0.75,
        review: 0.45,
    }
}

fn shadow() -> AuthOutcome {
    AuthOutcome::Shadow {
        reason: "test hold".to_string(),
    }
}

fn enforce_config() -> DecisionModelConfig {
    DecisionModelConfig {
        enabled: true,
        mode: "enforce".to_string(),
        threshold_act: 0.75,
        threshold_review: 0.45,
        ..Default::default()
    }
}

#[test]
fn authorized_point_enforces_while_sibling_shadows() {
    let _g = lock();
    // One registry authorizing recall only: the same query enforces one
    // point while the unregistered sibling holds.
    let recall = effective_config(&enforce_config(), &authorized());
    assert_eq!(recall.mode, "enforce");
    assert!((recall.threshold_act - 0.75).abs() < f32::EPSILON);
    let triage = effective_config(&enforce_config(), &shadow());
    assert_eq!(triage.mode, "shadow", "unregistered points stay shadow");
    // Thresholds ride the entry, never the config, when authorized.
    let hot = AuthOutcome::Authorized {
        act: 0.9,
        review: 0.8,
    };
    let strict = effective_config(&enforce_config(), &hot);
    assert!((strict.threshold_act - 0.9).abs() < f32::EPSILON);
    assert!((strict.threshold_review - 0.8).abs() < f32::EPSILON);
    // Disabled never enforces, even authorized.
    let mut off = enforce_config();
    off.enabled = false;
    assert_eq!(effective_config(&off, &authorized()).mode, "shadow");
}

#[test]
fn triage_serves_judged_verdicts_only_when_earned() {
    let _g = lock();
    let backend = Counting {
        labels: vec![("relevant".to_string(), 0.95)],
        sends: AtomicUsize::new(0),
    };
    // Earned: the confident verdict authorizes its class.
    let earned = triage_residual(
        &backend,
        &enforce_config(),
        "warning: unused variable",
        &["removal".to_string()],
        None,
        &authorized(),
    );
    assert!(
        matches!(earned, codanna::maintain::TriageVerdict::Mechanical { .. }),
        "{earned:?}"
    );
    assert_eq!(backend.sends.load(Ordering::SeqCst), 1);
    // Revert branch: the same configured gate holds without a single send
    // when the triple is unregistered — shadow default, no code deleted.
    let backend = Counting {
        labels: vec![("relevant".to_string(), 0.95)],
        sends: AtomicUsize::new(0),
    };
    let twin = Counting {
        labels: vec![("relevant".to_string(), 0.95)],
        sends: AtomicUsize::new(0),
    };
    let held = triage_residual(
        &backend,
        &enforce_config(),
        "warning: unused variable",
        &["removal".to_string()],
        Some(&twin),
        &shadow(),
    );
    assert!(
        matches!(held, codanna::maintain::TriageVerdict::NeedsHuman),
        "{held:?}"
    );
    assert_eq!(
        backend.sends.load(Ordering::SeqCst),
        0,
        "hold dials nothing"
    );
    assert_eq!(
        twin.sends.load(Ordering::SeqCst),
        0,
        "twin stays silent too"
    );
}

#[test]
fn demote_markers_and_gaps_survive_enforcement() {
    let _g = lock();
    // Mid verdicts demote with their marker instead of vanishing.
    let backend = Counting {
        labels: vec![("relevant".to_string(), 0.5)],
        sends: AtomicUsize::new(0),
    };
    let filtered = decision_filter(&backend, &enforce_config(), "s", &["fn f() {}".to_string()]);
    assert_eq!(filtered.demoted, 1);
    assert_eq!(filtered.actions[0].action, RowKind::Demote);
    // Faults degrade open with a labelled gap, never an empty success.
    struct Down;
    impl DecideBackend for Down {
        fn judge(&self, _s: &str, _e: &[String]) -> Result<JudgeOutput, DecisionFault> {
            Err(DecisionFault::Unavailable("down".to_string()))
        }
        fn backend_name(&self) -> &'static str {
            "remote"
        }
    }
    let degraded = decision_filter(&Down, &enforce_config(), "s", &["fn f() {}".to_string()]);
    assert!(degraded.gap_note.is_some());
    assert_eq!(degraded.actions.len(), 1);
    assert_eq!(degraded.transport, "remote:degraded:unavailable");
}

#[test]
fn exact_paths_bypass_the_ladder_without_sends() {
    let _g = lock();
    let ladder = Ladder::new().unwrap();
    let backend = Counting {
        labels: vec![],
        sends: AtomicUsize::new(0),
    };
    let bypass = LadderCtx {
        point: DecisionPoint::RecallRelevance,
        model: "m",
        endpoint: "e",
        bypass: true,
        spec_version: 1,
    };
    let composed = LadderBackend::new(&ladder, &backend, bypass);
    let out = composed.judge("symbol_id:42", &["x".to_string()]).unwrap();
    assert!(out.verdicts.is_empty());
    assert_eq!(backend.sends.load(Ordering::SeqCst), 0);
    assert_eq!(composed.last_rungs(), vec![Rung::Rule]);
}

#[test]
fn fix_surfaces_share_row_sets() {
    let _g = lock();
    let report = WaveReport {
        waves_run: 2,
        formatted: 1,
        fixed: 1,
        fixed_files: vec!["src/a.rs".to_string()],
        escalated: vec![Escalation {
            file: "src/b.rs".to_string(),
            reason: "needs human".to_string(),
            lines: vec![3],
            fingerprint: "abc123".to_string(),
            detail: "detail".to_string(),
        }],
        clippy_invocations: 1,
        compile_fixed: 0,
        residual: vec![],
        feedback: vec![],
        package_failures: vec![],
        stopped: None,
        witness_clean: false,
    };
    let (fixed, escalated) = report_rows(&report);
    assert_eq!(fixed, vec!["src/a.rs".to_string()]);
    assert_eq!(escalated, vec!["src/b.rs".to_string()]);
    // The text surface is lossy by design (counts plus the escalated
    // table); identity holds where it renders: escalated files named in
    // both, fixed counts agreeing with the JSON array.
    let text = render_report_text(&report, 1, 0);
    for file in escalated.iter() {
        assert!(text.contains(file), "text names escalated {file}");
    }
    assert!(text.contains("1 fixed"), "text count agrees: {text}");
    // Frozen bytes: the refreshed count appended by the scope-convergence
    // change; re-freeze deliberately, never by drift.
    let frozen = "fix: 2 pass(es), 1 formatted, 1 fixed (0 compile), 1 reindexed, 0 refreshed\n\
╭──────────┬─────────────┬───────┬─────────────╮\n\
│ file     ┆ reason      ┆ lines ┆ fingerprint │\n\
╞══════════╪═════════════╪═══════╪═════════════╡\n\
│ src/b.rs ┆ needs human ┆ 3     ┆ abc123      │\n\
╰──────────┴─────────────┴───────┴─────────────╯\n\
--- src/b.rs ---\n\
detail";
    assert_eq!(text, frozen, "render bytes frozen");
    let json = render_report_json(&report, 1, &[], 0);
    let json_fixed: Vec<String> = json["fixed_files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let json_esc: Vec<String> = json["escalated"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["file"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(json_fixed, fixed);
    assert_eq!(json_esc, escalated);
}

#[test]
fn recall_stays_shadow_by_architecture_until_a_serving_caller_exists() {
    let _g = lock();
    // The recall consult resolves (registry + fingerprint), but no search
    // serving path judges through it: shadow_measure measures only.
    // This pins the boundary M9 deliberately does not cross.
    use codanna::config::Settings;
    let settings = Settings::default();
    let (model, endpoint) = recall_pair(&settings);
    assert_eq!(model, "decision");
    assert!(endpoint.is_empty(), "default decision has no remote leg");
    let ctx = recall_ctx(&model, &endpoint, false);
    assert_eq!(ctx.point, DecisionPoint::RecallRelevance);
    assert!(!ctx.bypass);
    // An empty registry authorizes nothing.
    let auth = authorize_point(None, DecisionPoint::RecallRelevance, "fp");
    assert!(matches!(auth, AuthOutcome::Shadow { .. }));
    let _ = authorize(&CalibrationRegistry::empty(), "recall.relevance", "fp", 1);
}

// M09 parity pins: wire, fault, audit, and golden behavior shared with
// the monorepo native backend. Verdict parity alone never earns a
// serving switch (see the retention note at the end of this file).
#[test]
fn fluent_empty_excerpts_judge_nothing_without_dialing() {
    use codanna::decision::FluentBackend;
    // No server exists at this URL; empty input must return before any send.
    let fluent = FluentBackend::new("http://127.0.0.1:9", "decision", 500);
    let out = fluent.judge("state", &[]).expect("empty judges nothing");
    assert!(out.verdicts.is_empty());
    assert_eq!(out.audit.request_bytes, 0);
    assert_eq!(out.audit.response_bytes, 0);
}

#[test]
fn fluent_mixed_outcomes_fail_whole_batch_like_legacy() {
    use codanna::decision::{DecideClient, FluentBackend};
    // One good answer, one decodeless body: both backends fail the whole
    // batch with Decode (per-item outcomes never partially zip).
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    std::thread::spawn(move || {
        for stream in listener.incoming().take(2) {
            let mut stream = stream.expect("accept");
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let mut expected: Option<usize> = None;
            while expected.is_none_or(|total| raw.len() < total) {
                let n = std::io::Read::read(&mut stream, &mut buf).expect("read");
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if expected.is_none()
                    && let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let head = String::from_utf8_lossy(&raw[..end]).to_ascii_lowercase();
                    let length = head
                        .lines()
                        .find_map(|line| line.strip_prefix("content-length:"))
                        .map_or(0, |v| v.trim().parse::<usize>().unwrap_or(0));
                    expected = Some(end + 4 + length);
                }
            }
            let payload = serde_json::json!({
                "answers": {
                    "q1": {"type": "score", "score": 100.0,
                           "probabilities": {"2": 0.9}, "legend": {"2": {"score": 100}},
                           "confidence": 0.9},
                    "q2": {"oops": true},
                }
            })
            .to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = std::io::Write::write_all(&mut stream, response.as_bytes());
        }
    });
    let url = format!("http://{addr}");
    let fluent = FluentBackend::new(&url, "decision", 2000);
    let err = fluent
        .judge("s", &["a".to_string(), "b".to_string()])
        .expect_err("q2 decodeless faults the batch");
    assert!(
        matches!(err, codanna::decision::DecisionFault::Decode(_)),
        "whole-batch Decode, got {err:?}"
    );
    // Legacy decodes the same payload the same way.
    let legacy = DecideClient::new(&url, "decision", 2000).expect("client");
    let err = legacy
        .judge_batch("s", &["a".to_string(), "b".to_string()])
        .expect_err("legacy agrees: whole-batch Decode");
    assert!(
        matches!(err, codanna::decision::DecisionFault::Decode(_)),
        "legacy parity, got {err:?}"
    );
}

#[test]
fn fluent_rejection_taxonomy_matches_legacy_without_retry() {
    use codanna::decision::{DecideClient, FluentBackend};
    // 400 is a permanent rejection on both legs: no retry, one POST each.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hits_c = std::sync::Arc::clone(&hits);
    std::thread::spawn(move || {
        for stream in listener.incoming().take(2) {
            let mut stream = stream.expect("accept");
            let mut raw = Vec::new();
            let mut buf = [0u8; 1024];
            let mut expected: Option<usize> = None;
            while expected.is_none_or(|total| raw.len() < total) {
                let n = std::io::Read::read(&mut stream, &mut buf).expect("read");
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if expected.is_none()
                    && let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let head = String::from_utf8_lossy(&raw[..end]).to_ascii_lowercase();
                    let length = head
                        .lines()
                        .find_map(|line| line.strip_prefix("content-length:"))
                        .map_or(0, |v| v.trim().parse::<usize>().unwrap_or(0));
                    expected = Some(end + 4 + length);
                }
            }
            hits_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let response =
                "HTTP/1.1 400 Bad Request\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
            let _ = std::io::Write::write_all(&mut stream, response.as_bytes());
        }
    });
    let url = format!("http://{addr}");
    let fluent = FluentBackend::new(&url, "decision", 2000);
    let err = fluent
        .judge("s", &["a".to_string()])
        .expect_err("400 rejects");
    assert!(
        matches!(err, codanna::decision::DecisionFault::Rejected(_)),
        "fluent rejects, got {err:?}"
    );
    let legacy = DecideClient::new(&url, "decision", 2000).expect("client");
    let err = legacy
        .judge_batch("s", &["a".to_string()])
        .expect_err("legacy rejects");
    assert!(
        matches!(err, codanna::decision::DecisionFault::Rejected(_)),
        "legacy parity, got {err:?}"
    );
    assert_eq!(
        hits.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "no retries"
    );
}

#[test]
fn fluent_audit_bytes_are_redacted_actuals() {
    use codanna::decision::FluentBackend;
    // Secret-shaped state: no raw secret may appear on the wire or in
    // the audit record. Loopback sends are silent by boundary design
    // (no log spam on the trusted path), so the served audit carries
    // zeroed lengths — actual transport metadata (silent), never
    // shaped-length estimates of raw secrets. Remote redaction plus
    // per-send audit is pinned on the monorepo boundary itself
    // (`decision_boundary::remote_with_flag_redacts_and_audits`).
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    std::thread::spawn(move || {
        for stream in listener.incoming().take(1) {
            let mut stream = stream.expect("accept");
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let mut expected: Option<usize> = None;
            while expected.is_none_or(|total| raw.len() < total) {
                let n = std::io::Read::read(&mut stream, &mut buf).expect("read");
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if expected.is_none()
                    && let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let head = String::from_utf8_lossy(&raw[..end]).to_ascii_lowercase();
                    let length = head
                        .lines()
                        .find_map(|line| line.strip_prefix("content-length:"))
                        .map_or(0, |v| v.trim().parse::<usize>().unwrap_or(0));
                    expected = Some(end + 4 + length);
                }
            }
            // No raw secret may arrive on the wire.
            let body_start = raw
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map_or(raw.len(), |i| i + 4);
            let body = String::from_utf8_lossy(&raw[body_start..]).to_string();
            assert!(!body.contains("192.168.1.1"), "raw secret sent: {body}");
            let payload = serde_json::json!({
                "answers": {
                    "q1": {"type": "score", "score": 100.0,
                           "probabilities": {"2": 0.9}, "legend": {"2": {"score": 100}},
                           "confidence": 0.9},
                }
            })
            .to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = std::io::Write::write_all(&mut stream, response.as_bytes());
        }
    });
    let url = format!("http://{addr}");
    let fluent = FluentBackend::new(&url, "decision", 2000);
    let out = fluent
        .judge("server 192.168.1.1 down", &["excerpt".to_string()])
        .expect("judges");
    assert_eq!(out.verdicts.len(), 1);
    // Loopback silence: zeroed lengths are the actual transport
    // metadata for the trusted path, not estimates.
    assert_eq!(out.audit.request_bytes, 0);
    let encoded = serde_json::to_string(&out.audit).expect("encode audit");
    assert!(
        !encoded.contains("192.168.1.1"),
        "audit leaks secret: {encoded}"
    );
}
