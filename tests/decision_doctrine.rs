//! Doctrine pins: one home per mechanism, probe/audit agreement.

use codanna::config::DecisionConfig;
use codanna::decision::{
    AuthOutcome, DecideBackend, DecideClient, FluentBackend, decision_filter, effective_config,
    model_fingerprint,
};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn lock() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn count_definitions(needle: &str) -> usize {
    let mut hits = 0;
    for entry in walkdir::WalkDir::new("src").into_iter().filter_map(Result::ok) {
        if entry.path().extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let source = std::fs::read_to_string(entry.path()).unwrap();
        hits += source.matches(needle).count();
    }
    hits
}

#[test]
fn single_home_per_mechanism() {
    let _g = lock();
    // One validator, one bridge, one truncation choke, one taxonomy, one
    // wire builder family, one trait: seconds are defects, not shortcuts.
    // The batch_body needles carry their paren so the frozen entry point
    // and its explicit-rubric generalization pin separately: one of each.
    for (needle, want) in [
        ("fn check_endpoint_base_url", 1),
        ("fn run_async", 1),
        ("fn truncate_excerpt", 1),
        ("enum RowKind", 1),
        ("fn batch_body(", 1),
        ("fn batch_body_with_instructions(", 1),
        ("trait DecideBackend", 1),
        ("fn twin_agreement", 1),
        ("fn authorize_point", 1),
        ("fn resolve_embedding_source", 1),
    ] {
        let got = count_definitions(needle);
        assert_eq!(got, want, "single home for {needle}: found {got}");
    }
}

#[test]
fn probe_and_audit_agree_on_endpoint_identity() {
    let _g = lock();
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{addr}");
    std::thread::spawn(move || {
        for stream in listener.incoming().take(3) {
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
            // Probe (noul) and judges (score) share one shape here: the
            // probe only reads status, the judges read the answers.
            let payload = serde_json::json!({"answers": {"q1": {
                "type": "score", "score": 100.0,
                "probabilities": {"0": 0.03, "1": 0.04, "2": 0.93},
                "legend": {"0": {"label": "irrelevant"}, "1": {"label": "partial"}, "2": {"label": "relevant"}},
                "confidence": 0.93,
            }}}).to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    let legacy = DecideClient::new(&url, "decision", 2000).unwrap();
    let fluent = FluentBackend::new(&url, "decision", 2000);
    // Probe agrees the endpoint speaks the contract.
    assert!(matches!(legacy.probe(), codanna::decision::ProbeOutcome::Supported));
    // Audits from both clients name the same endpoint identity.
    let a = legacy.judge("s", &["e".to_string()]).unwrap().audit;
    let b = fluent.judge("s", &["e".to_string()]).unwrap().audit;
    assert_eq!(a.model_fingerprint, model_fingerprint("decision"));
    assert_eq!(a.model_fingerprint, b.model_fingerprint);
    assert_eq!(a.host, b.host);
    assert_eq!(a.host, "127.0.0.1", "audit names the endpoint host");
}

#[test]
fn authorized_with_shipped_thresholds_is_legacy_identical() {
    let _g = lock();
    // Promoting exactly the shipped pair changes nothing: the effective
    // config equals the legacy config field for field.
    let base = DecisionConfig {
        enabled: true,
        mode: "enforce".to_string(),
        threshold_act: 0.75,
        threshold_review: 0.45,
        ..Default::default()
    };
    let auth = AuthOutcome::Authorized { act: 0.75, review: 0.45 };
    let effective = effective_config(&base, &auth);
    assert_eq!(effective.mode, base.mode);
    assert!((effective.threshold_act - base.threshold_act).abs() < f32::EPSILON);
    assert!((effective.threshold_review - base.threshold_review).abs() < f32::EPSILON);
    // And the filter serves identically through either config.
    struct Stub;
    impl codanna::decision::DecideBackend for Stub {
        fn judge(
            &self,
            _s: &str,
            excerpts: &[String],
        ) -> Result<codanna::decision::JudgeOutput, codanna::decision::DecisionFault> {
            use codanna::decision::{AuditRecord, ScoreVerdict};
            Ok(codanna::decision::JudgeOutput {
                verdicts: excerpts
                    .iter()
                    .map(|_| ScoreVerdict {
                        label: "relevant".to_string(),
                        confidence: 0.95,
                        distribution: vec![("relevant".to_string(), 0.95)],
                    })
                    .collect(),
                audit: AuditRecord {
                    call_id: 1,
                    model: "m".to_string(),
                    host: "h".to_string(),
                    request_bytes: 0,
                    response_bytes: 0,
                    point: "recall.relevance".to_string(),
                    spec_version: 1,
                    model_fingerprint: model_fingerprint("m"),
                },
            })
        }
        fn backend_name(&self) -> &'static str {
            "stub"
        }
    }
    let excerpts = vec!["fn f() {}".to_string()];
    let a = decision_filter(&Stub, &base, "s", &excerpts);
    let b = decision_filter(&Stub, &effective, "s", &excerpts);
    assert_eq!(a.actions, b.actions);
}
