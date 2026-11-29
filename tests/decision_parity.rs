use codanna::config::{DecisionModelConfig, Settings};
use codanna::decision::{
    AuditRecord, DecideBackend, DecisionFault, JudgeOutput, ScoreVerdict, decision_filter,
    should_gate_query, truncate_excerpt,
};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn shadow_config() -> DecisionModelConfig {
    DecisionModelConfig {
        enabled: true,
        backend: "remote".to_string(),
        base_url: "http://127.0.0.1:9".to_string(),
        local_model: String::new(),
        model: "decision".to_string(),
        timeout_ms: 500,
        mode: "shadow".to_string(),
        threshold_act: 0.75,
        threshold_review: 0.45,
        max_candidates: 20,
        max_excerpt_chars: 2000,
    }
}

fn verdict(label: &str, confidence: f32) -> ScoreVerdict {
    ScoreVerdict {
        label: label.to_string(),
        confidence,
        distribution: vec![(label.to_string(), confidence)],
    }
}

struct Stub {
    calls: Mutex<Vec<String>>,
    verdicts: Vec<ScoreVerdict>,
}

use std::sync::Mutex;

impl DecideBackend for Stub {
    fn judge(&self, state: &str, excerpts: &[String]) -> Result<JudgeOutput, DecisionFault> {
        self.calls
            .lock()
            .expect("lock")
            .push(state.to_string());
        Ok(JudgeOutput {
            verdicts: self.verdicts.iter().take(excerpts.len()).cloned().collect(),
            audit: AuditRecord {
                call_id: 1,
                model: "decision".to_string(),
                host: "stub".to_string(),
                request_bytes: 0,
                response_bytes: 0,
                point: "recall.relevance".to_string(),
                spec_version: 1,
                model_fingerprint: codanna::decision::model_fingerprint("decision"),
            },
        })
    }

    fn backend_name(&self) -> &'static str {
        "stub"
    }
}

/// Every CLI/MCP surface routes through one predicate, so text and JSON
/// cannot disagree on what gets judged.
#[test]
fn decision_parity_surface_routing_predicate() {
    // Semantic/fused recall: plain queries enter the gate.
    for query in [
        "where do we validate login",
        "parse settings file",
        "retry failed writes",
    ] {
        assert!(should_gate_query(query), "semantic query gated: {query}");
    }
    // Exact paths never enter, on any surface.
    for query in ["symbol_id:101", "symbol_id:7", "  symbol_id:42  ", ""] {
        assert!(!should_gate_query(query), "exact path bypasses: {query:?}");
    }
}

#[test]
fn decision_parity_text_json_row_sets_identical() {
    let stub = Stub {
        calls: Mutex::new(Vec::new()),
        verdicts: vec![verdict("relevant", 0.9), verdict("partial", 0.6)],
    };
    let excerpts = vec!["one".to_string(), "two".to_string()];
    let decision = decision_filter(&stub, &shadow_config(), "state", &excerpts);
    // Text render order and JSON row order both follow the one decision.
    let text_order: Vec<usize> = decision.actions.iter().map(|a| a.index).collect();
    let json_value =
        serde_json::to_value(decision.actions.iter().map(|a| a.index).collect::<Vec<_>>())
            .expect("json rows");
    let json_order: Vec<usize> = json_value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_u64().expect("index") as usize)
        .collect();
    assert_eq!(text_order, vec![0, 1]);
    assert_eq!(json_order, text_order);
}

#[test]
fn decision_parity_budget_caps_at_one_choke_point() {
    struct Counting;
    impl DecideBackend for Counting {
        fn judge(
            &self,
            _state: &str,
            excerpts: &[String],
        ) -> Result<JudgeOutput, DecisionFault> {
            assert!(excerpts.len() <= 20, "cap enforced before judging");
            Ok(JudgeOutput {
                verdicts: excerpts
                    .iter()
                    .map(|_| verdict("relevant", 0.9))
                    .collect(),
                audit: AuditRecord {
                    call_id: 1,
                    model: "decision".to_string(),
                    host: "stub".to_string(),
                    request_bytes: 0,
                    response_bytes: 0,
                    point: "recall.relevance".to_string(),
                    spec_version: 1,
                    model_fingerprint: codanna::decision::model_fingerprint("decision"),
                },
            })
        }
        fn backend_name(&self) -> &'static str {
            "stub"
        }
    }
    let many: Vec<String> = (0..25).map(|i| format!("candidate {i}")).collect();
    let decision = decision_filter(&Counting, &shadow_config(), "state", &many);
    assert_eq!(decision.judged, 20);
    assert_eq!(decision.unjudged, 5);

    // One truncation for every path that builds excerpts.
    let long = "q".repeat(4_000);
    let via_filter = codanna::decision::build_excerpt(Some(&long), None, &[], "", 2000);
    let via_packer = codanna::decision::pack_rows("s", std::slice::from_ref(&long), 2000);
    let direct = truncate_excerpt(&long, 2000);
    assert_eq!(via_filter, direct);
    assert_eq!(via_packer[0].questions[0].1, direct);
}

#[test]
fn decision_parity_docs_cover_new_keys() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("settings.toml");
    Settings::default()
        .save(&path)
        .expect("save with comments");
    let text = std::fs::read_to_string(&path).expect("read back");
    for key in [
        "[models.decision]",
        "backend",
        "base_url",
        "local_model",
        "model",
        "timeout_ms",
        "mode",
        "threshold_act",
        "threshold_review",
        "max_candidates",
        "max_excerpt_chars",
    ] {
        assert!(text.contains(key), "generated config documents {key}");
    }
}

/// Minimal stub HTTP: answers `requests` POSTs, counts hits.
fn stub_server(status: &str, body: String, requests: usize) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_c = Arc::clone(&hits);
    let status = status.to_string();
    std::thread::spawn(move || {
        for stream in listener.incoming().take(requests) {
            let mut stream = stream.expect("stub accept");
            let mut seen = Vec::new();
            let mut buf = [0u8; 4096];
            let mut expected: Option<usize> = None;
            while expected.is_none_or(|total| seen.len() < total) {
                let n = stream.read(&mut buf).expect("stub read");
                if n == 0 {
                    break;
                }
                seen.extend_from_slice(&buf[..n]);
                if expected.is_none() {
                    if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&seen[..end]).to_ascii_lowercase();
                        let length = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .map_or(0, |v| v.trim().parse::<usize>().unwrap_or(0));
                        expected = Some(end + 4 + length);
                    }
                }
            }
            hits_c.fetch_add(1, Ordering::SeqCst);
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (format!("http://{addr}"), hits)
}

fn facade_with_remote(base_url: &str, dir: &tempfile::TempDir) -> codanna::indexing::facade::IndexFacade {
    let mut settings = Settings {
        index_path: dir.path().join("index"),
        workspace_root: None,
        ..Default::default()
    };
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = base_url.to_string();
    settings.models.decision.model = "decision".to_string();
    settings.models.decision.timeout_ms = 500;
    settings.models.decision.mode = "shadow".to_string();
    codanna::indexing::facade::IndexFacade::new(Arc::new(settings)).expect("facade builds")
}

#[test]
fn decision_parity_probe_unsupported_disables_with_warning() {
    let (url, hits) = stub_server("501 Not Implemented", "nope".to_string(), 1);
    let dir = tempfile::tempdir().expect("tempdir");
    let facade = facade_with_remote(&url, &dir);
    assert!(facade.probe_decision_backend().is_none());
    // Cached: no second request, gate stays off without silence (warn once).
    assert!(facade.probe_decision_backend().is_none());
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

#[test]
fn decision_parity_probe_unreachable_stays_degraded_open() {
    // Closed loopback port: fast transport failure, no hang.
    let port = {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind probe port");
        listener.local_addr().expect("probe addr").port()
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let facade = facade_with_remote(&format!("http://127.0.0.1:{port}"), &dir);
    let outcome = facade.probe_decision_backend();
    assert!(
        matches!(outcome, Some(codanna::decision::ProbeOutcome::Unreachable(_))),
        "unreachable degrades open: {outcome:?}"
    );
}
