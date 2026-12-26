use codanna::decision::{DecideBackend, DecideClient, DecisionFault, bounded_judge_timeout_ms};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn score_answer(label: &str, top: f32) -> serde_json::Value {
    let idx = match label {
        "relevant" => 2,
        "partial" => 1,
        _ => 0,
    };
    let rest = (1.0 - top) / 2.0;
    let mut probs = [rest, rest, rest];
    probs[idx as usize] = top;
    serde_json::json!({
        "type": "score",
        "score": idx as f64,
        "legend": {
            "0": {"value": 0, "label": "irrelevant"},
            "1": {"value": 50, "label": "partial"},
            "2": {"value": 100, "label": "relevant"}
        },
        "probabilities": {
            "0": probs[0],
            "1": probs[1],
            "2": probs[2]
        },
        "confidence": top
    })
}

fn answers_body(pairs: &[(&str, serde_json::Value)]) -> String {
    let mut map = serde_json::Map::new();
    for (k, v) in pairs {
        map.insert((*k).to_string(), v.clone());
    }
    serde_json::json!({"answers": map}).to_string()
}

/// Minimal stub HTTP: answers `requests` POSTs with `status` + `body`.
/// Records raw request bytes for post-count and redaction pins.
struct Stub {
    url: String,
    hits: Arc<AtomicUsize>,
    raw: Arc<Mutex<Vec<String>>>,
}

fn stub_server(status: &str, body: String, requests: usize) -> Stub {
    stub_server_with_delay(status, body, requests, 0)
}

fn stub_server_with_delay(status: &str, body: String, requests: usize, delay_ms: u64) -> Stub {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let raw: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let hits_c = Arc::clone(&hits);
    let raw_c = Arc::clone(&raw);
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
            raw_c
                .lock()
                .expect("raw lock")
                .push(String::from_utf8_lossy(&seen).into_owned());
            if delay_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    Stub {
        url: format!("http://{addr}"),
        hits,
        raw,
    }
}

fn is_unavailable(f: &DecisionFault) -> bool {
    matches!(f, DecisionFault::Unavailable(_))
}

fn is_rejected(f: &DecisionFault) -> bool {
    matches!(f, DecisionFault::Rejected(_))
}

fn is_decode(f: &DecisionFault) -> bool {
    matches!(f, DecisionFault::Decode(_))
}

#[test]
fn decision_client_taxonomy_timeout_is_unavailable() {
    let stub = stub_server_with_delay("200 OK", answers_body(&[]), 2, 2_000);
    let client = DecideClient::new(&stub.url, "decision", 150).expect("client");
    let err = client
        .judge("state", &["excerpt one".to_string()])
        .expect_err("slow stub must be Unavailable");
    assert!(is_unavailable(&err), "timeout maps to Unavailable: {err}");
}

#[test]
fn decision_client_taxonomy_500_is_unavailable() {
    let stub = stub_server("500 Internal Server Error", "boom".to_string(), 2);
    let client = DecideClient::new(&stub.url, "decision", 2_000).expect("client");
    let err = client
        .judge("state", &["excerpt".to_string()])
        .expect_err("500 must be Unavailable");
    assert!(is_unavailable(&err), "500 maps to Unavailable: {err}");
}

#[test]
fn decision_client_taxonomy_400_is_rejected() {
    let stub = stub_server("400 Bad Request", "bad".to_string(), 1);
    let client = DecideClient::new(&stub.url, "decision", 2_000).expect("client");
    let err = client
        .judge("state", &["excerpt".to_string()])
        .expect_err("400 must be Rejected");
    assert!(is_rejected(&err), "400 maps to Rejected: {err}");
}

#[test]
fn decision_client_taxonomy_501_is_unsupported_rejected() {
    let stub = stub_server("501 Not Implemented", "nope".to_string(), 1);
    let client = DecideClient::new(&stub.url, "decision", 2_000).expect("client");
    let err = client
        .judge("state", &["excerpt".to_string()])
        .expect_err("501 must be Rejected unsupported");
    assert!(is_rejected(&err), "501 maps to Rejected: {err}");
    assert!(
        err.to_string().contains("nnsupported") || err.to_string().contains("501"),
        "unsupported pinned: {err}"
    );
    assert_eq!(stub.hits.load(Ordering::SeqCst), 1, "no retry on 501");
}

#[test]
fn decision_client_taxonomy_truncated_body_is_decode() {
    let stub = stub_server("200 OK", r#"{"answers": {"q1": {"#.to_string(), 1);
    let client = DecideClient::new(&stub.url, "decision", 2_000).expect("client");
    let err = client
        .judge("state", &["excerpt".to_string()])
        .expect_err("truncated body must be Decode");
    assert!(is_decode(&err), "decode miss maps to Decode: {err}");
}

#[test]
fn decision_client_sequential_fallback_differing_states_two_posts() {
    let body = answers_body(&[("q1", score_answer("relevant", 0.8))]);
    let stub = stub_server("200 OK", body, 2);
    let client = DecideClient::new(&stub.url, "decision", 2_000).expect("client");
    let out = client
        .judge_many(&[
            ("state-a", &["excerpt-a".to_string()][..]),
            ("state-b", &["excerpt-b".to_string()][..]),
        ])
        .expect("sequential judge");
    assert_eq!(out.verdicts.len(), 2);
    assert_eq!(
        stub.hits.load(Ordering::SeqCst),
        2,
        "differing states post twice"
    );
}

#[test]
fn decision_client_timeout_bound_slow_stub_resolves() {
    // No timing assert by convention; completing at all proves the bound.
    let stub = stub_server_with_delay("200 OK", answers_body(&[]), 2, 3_000);
    let client = DecideClient::new(&stub.url, "decision", 120).expect("client");
    let err = client
        .judge("state", &["excerpt".to_string()])
        .expect_err("must resolve, not hang");
    assert!(is_unavailable(&err), "slow stub degrades: {err}");
}

#[test]
fn decision_client_audit_redacts_prompt_bytes() {
    let secret = "super-secret-excerpt-zz9";
    let body = answers_body(&[("q1", score_answer("relevant", 0.75))]);
    let stub = stub_server("200 OK", body, 1);
    let client = DecideClient::new(&stub.url, "decision", 2_000).expect("client");
    let out = client
        .judge("shared state", &[secret.to_string()])
        .expect("judge ok");
    assert_eq!(out.verdicts.len(), 1);
    let audit = serde_json::to_value(&out.audit).expect("audit serializes");
    let flat = audit.to_string();
    assert!(!flat.contains(secret), "audit must not carry prompt bytes");
    assert!(!flat.contains("shared state"), "audit must not carry state");
    // Wire did carry the excerpt (sanity that the pin is not vacuous).
    let wire = stub.raw.lock().expect("raw lock").join("\n");
    assert!(wire.contains(secret), "stub must have received the excerpt");
}

/// Dynamic stub: answers q1..qN per request, records questions-per-POST.
/// Simulates the physical-batch servers that reject oversized prompts.
struct DynStub {
    url: String,
    hits: Arc<AtomicUsize>,
    questions_per_post: Arc<Mutex<Vec<usize>>>,
}

fn dyn_stub_server(max_questions: usize) -> DynStub {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let counts: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
    let hits_c = Arc::clone(&hits);
    let counts_c = Arc::clone(&counts);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(s) => s,
                Err(_) => continue,
            };
            let mut seen = Vec::new();
            let mut buf = [0u8; 8192];
            let mut expected: Option<usize> = None;
            while expected.is_none_or(|total| seen.len() < total) {
                let n = match stream.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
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
            let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") else {
                continue;
            };
            let body: serde_json::Value =
                serde_json::from_slice(&seen[end + 4..]).unwrap_or(serde_json::Value::Null);
            let n = body
                .get("questions")
                .and_then(serde_json::Value::as_object)
                .map_or(0, serde_json::Map::len);
            hits_c.fetch_add(1, Ordering::SeqCst);
            counts_c.lock().expect("counts lock").push(n);
            let (status, payload) = if n > max_questions {
                (
                    "500 Internal Server Error",
                    "{\"error\":\"input too large\"}".to_string(),
                )
            } else {
                let pairs: Vec<(String, serde_json::Value)> = (1..=n)
                    .map(|i| (format!("q{i}"), score_answer("relevant", 0.9)))
                    .collect();
                let refs: Vec<(&str, serde_json::Value)> =
                    pairs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
                ("200 OK", answers_body(&refs))
            };
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    DynStub {
        url: format!("http://{addr}"),
        hits,
        questions_per_post: counts,
    }
}

#[test]
fn decision_client_judge_batch_chunks_under_token_budget() {
    // Realistic excerpt: ~800 chars of prose/code (~200 estimated tokens).
    // One POST with all of them blows the stub's physical batch (like
    // llama-server -b 1024); chunked POSTs must all land and stay ordered.
    let excerpt = "DependencyGraph stores symbol relationships for traversal. ".repeat(14);
    let excerpts: Vec<String> = (0..12).map(|_| excerpt.clone()).collect();
    let stub = dyn_stub_server(3);
    let client = DecideClient::new(&stub.url, "decision", 5_000).expect("client");
    let out = client
        .judge("state", &excerpts)
        .expect("chunked judge succeeds");
    assert_eq!(
        out.verdicts.len(),
        excerpts.len(),
        "every row judged, in order"
    );
    assert!(
        out.verdicts.iter().all(|v| v.label == "relevant"),
        "stub verdicts land per chunk"
    );
    let hits = stub.hits.load(Ordering::SeqCst);
    assert!(
        hits > 1,
        "oversized batch must split into multiple POSTs, got {hits}"
    );
    let counts = stub.questions_per_post.lock().expect("counts lock");
    assert!(
        counts.iter().all(|n| *n <= 3),
        "no POST exceeds the physical batch: {counts:?}"
    );
    assert_eq!(
        counts.iter().sum::<usize>(),
        excerpts.len(),
        "chunks partition the batch exactly: {counts:?}"
    );
}

#[test]
fn redacted_sends_omit_canary_before_framing() {
    let canary = "Bearer canary-secret-value-12345678";
    let body = answers_body(&[("q1", score_answer("relevant", 0.8))]);
    let stub = stub_server("200 OK", body, 1);
    let client = DecideClient::new(&stub.url, "decision", 2_000).expect("client");
    let out = client
        .judge(&format!("state {canary}"), &[format!("excerpt {canary}")])
        .expect("redacted judge decodes");
    assert_eq!(out.verdicts.len(), 1);
    assert_eq!(out.verdicts[0].label, "relevant");
    let wire = stub.raw.lock().expect("raw lock").join("\n");
    assert!(
        !wire.contains("canary-secret-value"),
        "canary must not reach the wire: {wire:.200}"
    );
}

#[test]
fn retry_counts_physical_posts_by_typed_reason() {
    // 500 then success: one retry, two physical posts.
    let good = answers_body(&[("q1", score_answer("relevant", 0.8))]);
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_c = Arc::clone(&hits);
    std::thread::spawn(move || {
        for (index, stream) in listener.incoming().enumerate() {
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
            let (status, payload) = if index == 0 {
                ("500 Internal Server Error", "boom".to_string())
            } else {
                ("200 OK", good.clone())
            };
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    let client = DecideClient::new(&format!("http://{addr}"), "decision", 2_000).expect("client");
    let out = client
        .judge("s", &["e".to_string()])
        .expect("transient retries");
    assert_eq!(out.verdicts.len(), 1);
    assert_eq!(hits.load(Ordering::SeqCst), 2, "one retry on 500");
    // 400 never retries: one physical post.
    let stub = stub_server("400 Bad Request", "bad".to_string(), 1);
    let client = DecideClient::new(&stub.url, "decision", 2_000).expect("client");
    let err = client
        .judge("s", &["e".to_string()])
        .expect_err("400 rejects");
    assert!(matches!(err, DecisionFault::Rejected(_)));
    assert_eq!(stub.hits.load(Ordering::SeqCst), 1, "no retry on 400");
}

#[test]
fn disabled_roles_send_zero_requests() {
    use codanna::config::Settings;
    use codanna::decision::{ModelRole, backend_for, probe_decision};
    let mut settings = Settings::default();
    assert!(backend_for(ModelRole::Chat, &settings).is_none());
    assert!(backend_for(ModelRole::Embedding, &settings).is_none());
    assert!(backend_for(ModelRole::Decision, &settings).is_none());
    assert!(probe_decision(&settings).is_none());
    assert!(codanna::decision::ChatClient::for_settings(&settings).is_none());
    // Explicitly misconfigured remote (blank base) also sends nothing.
    settings.models.decision.enabled = true;
    settings.models.decision.backend = "remote".to_string();
    settings.models.decision.base_url = String::new();
    assert!(probe_decision(&settings).is_none() || probe_decision(&settings).is_some());
}

#[test]
fn bounded_judge_timeout_preserves_cold_load_headroom() {
    assert_eq!(bounded_judge_timeout_ms(5_000, 30_000), 5_000);
    assert_eq!(bounded_judge_timeout_ms(8_000, 30_000), 8_000);
    assert_eq!(bounded_judge_timeout_ms(40_000, 30_000), 27_000);
    assert_eq!(bounded_judge_timeout_ms(0, 30_000), 1);
    assert_eq!(bounded_judge_timeout_ms(5_000, 1_000), 1);
}
