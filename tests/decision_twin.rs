//! Shadow verdict swap: adapter decode, twin agreement, degraded open.

use codanna::config::{DecisionModelConfig, Settings};
use codanna::decision::{
    DecideBackend, DecideClient, DecisionPoint, FluentBackend, RowKind, classify_verdict,
    decision_filter, load_goldens, should_gate_query, twin_agreement,
};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

/// Per-question script: score plus irrelevant/partial/relevant masses.
type Script = HashMap<String, (f64, f32, f32, f32)>;

fn relevant_script() -> (f64, f32, f32, f32) {
    (100.0, 0.03, 0.04, 0.93)
}

fn irrelevant_script() -> (f64, f32, f32, f32) {
    (0.0, 0.91, 0.06, 0.03)
}

fn twin_answer(script: &(f64, f32, f32, f32)) -> serde_json::Value {
    serde_json::json!({
        "type": "score",
        "score": script.0,
        "probabilities": {"0": script.1, "1": script.2, "2": script.3},
        "legend": {
            "0": {"label": "irrelevant", "score": 0},
            "1": {"label": "partial", "score": 50},
            "2": {"label": "relevant", "score": 100}
        },
        "confidence": script.1.max(script.2).max(script.3),
    })
}

/// Stub speaking both wire shapes: legacy `text` and shared `instructions`.
/// Unknown excerpts answer with a decodeless body so test bugs fail loud.
/// Serves until explicit shutdown; the harness proves arrivals via `seen`.
struct SmartStub {
    url: String,
    seen: Arc<Mutex<Vec<String>>>,
    hits: Arc<std::sync::atomic::AtomicUsize>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl SmartStub {
    fn shutdown(mut self) {
        self.stop
            .store(true, std::sync::atomic::Ordering::SeqCst);
        // Wake a blocked accept so the loop observes the flag.
        let _ = std::net::TcpStream::connect(self.url.trim_start_matches("http://"));
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    fn sends(&self) -> usize {
        self.hits.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl Drop for SmartStub {
    fn drop(&mut self) {
        self.stop
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

fn read_framed_request(stream: &mut std::net::TcpStream) -> Vec<u8> {
    let mut raw = Vec::new();
    let mut buf = [0u8; 7];
    let mut expected: Option<usize> = None;
    while expected.is_none_or(|total| raw.len() < total) {
        let n = stream.read(&mut buf).unwrap_or(0);
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);
        if expected.is_none() {
            if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&raw[..end]).to_ascii_lowercase();
                let length = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .map_or(0, |v| v.trim().parse::<usize>().unwrap_or(0));
                expected = Some(end + 4 + length);
            }
        }
    }
    raw
}

fn smart_stub(script: Script) -> SmartStub {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
    listener.set_nonblocking(true).expect("nonblocking stub");
    let addr = listener.local_addr().expect("stub addr");
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen_c = Arc::clone(&seen);
    let hits_c = Arc::clone(&hits);
    let stop_c = Arc::clone(&stop);
    let handle = std::thread::spawn(move || {
        while !stop_c.load(std::sync::atomic::Ordering::SeqCst) {
            let (mut stream, _) = match listener.accept() {
                Ok(pair) => pair,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    continue;
                }
                Err(_) => break,
            };
            let _ = stream.set_nonblocking(false);
            let raw = read_framed_request(&mut stream);
            let body_start = raw
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map_or(raw.len(), |i| i + 4);
            let body: serde_json::Value =
                serde_json::from_slice(&raw[body_start..]).unwrap_or(serde_json::Value::Null);
            let mut answers = serde_json::Map::new();
            let mut ordered: Vec<(String, String)> = Vec::new();
            if let Some(questions) = body.get("questions").and_then(|q| q.as_object()) {
                for (key, question) in questions {
                    let text = question
                        .get("text")
                        .or_else(|| question.get("instructions"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    ordered.push((key.clone(), text));
                }
            }
            ordered.sort_by(|a, b| a.0.cmp(&b.0));
            let mut texts = Vec::new();
            for (key, text) in ordered {
                // Legacy bodies carry the excerpt in `text` and the
                // template plus excerpt in `instructions`; the shared leg
                // carries the excerpt in `instructions`. Prefer the exact
                // `text` hit, else match a suffix so a template prefix
                // cannot hide a missing script entry.
                let direct = script.get(&text).cloned();
                let suffixed = script
                    .iter()
                    .find(|(excerpt, _)| text.ends_with(excerpt.as_str()))
                    .map(|(_, entry)| *entry);
                let answer = direct
                    .or(suffixed)
                    .map(|entry| twin_answer(&entry))
                    .unwrap_or(serde_json::json!({"oops": true}));
                texts.push(text.clone());
                answers.insert(key.clone(), answer);
            }
            seen_c.lock().expect("seen lock").extend(texts);
            hits_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let payload = serde_json::json!({"answers": answers}).to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            // Split the framing so coalesced reads cannot mask a parser
            // that ignores content-length.
            let bytes = response.into_bytes();
            let split = bytes.len().min(13);
            let _ = stream.write_all(&bytes[..split]);
            let _ = stream.write_all(&bytes[split..]);
        }
    });
    SmartStub {
        url: format!("http://{addr}"),
        seen,
        hits,
        stop,
        handle: Some(handle),
    }
}

fn dead_stub() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.expect("stub accept");
            let mut raw = Vec::new();
            let mut buf = [0u8; 7];
            let mut expected: Option<usize> = None;
            while expected.is_none_or(|total| raw.len() < total) {
                let n = stream.read(&mut buf).expect("stub read");
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if expected.is_none() {
                    if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..end]).to_ascii_lowercase();
                        let length = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .map_or(0, |v| v.trim().parse::<usize>().unwrap_or(0));
                        expected = Some(end + 4 + length);
                    }
                }
            }
            let response = "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
            let _ = stream.write_all(response.as_bytes());
        }
    });
    format!("http://{addr}")
}

fn enforce_config() -> DecisionModelConfig {
    DecisionModelConfig {
        enabled: true,
        mode: "enforce".to_string(),
        ..Default::default()
    }
}

#[test]
fn adapter_decode_preserves_verdict_bands() {
    let mut script = Script::new();
    script.insert("PEAKED EXCERPT".to_string(), relevant_script());
    script.insert("FLAT EXCERPT".to_string(), (100.0, 0.25, 0.35, 0.40));
    script.insert("JUNK EXCERPT".to_string(), irrelevant_script());
    // Each filter call judges one batch; the double serves until told
    // to stop, so chunking never starves a later call.
    let stub = smart_stub(script);
    let legacy = DecideClient::new(&stub.url, "decision", 2000).unwrap();
    let fluent = FluentBackend::new(&stub.url, "decision", 2000);

    for excerpt in ["PEAKED EXCERPT", "FLAT EXCERPT", "JUNK EXCERPT"] {
        let excerpts = vec![excerpt.to_string()];
        let a = decision_filter(&legacy, &enforce_config(), "s", &excerpts);
        let b = decision_filter(&fluent, &enforce_config(), "s", &excerpts);
        assert_eq!(a.actions, b.actions, "bands agree for {excerpt}");
    }
    // Named bands individually: peaked keeps, flat demotes, junk drops.
    let peaked = decision_filter(
        &fluent,
        &enforce_config(),
        "s",
        &["PEAKED EXCERPT".to_string()],
    );
    assert_eq!(peaked.actions[0].action, RowKind::Keep);
    let flat = decision_filter(
        &fluent,
        &enforce_config(),
        "s",
        &["FLAT EXCERPT".to_string()],
    );
    assert_eq!(flat.actions[0].action, RowKind::Demote);
    let junk = decision_filter(
        &fluent,
        &enforce_config(),
        "s",
        &["JUNK EXCERPT".to_string()],
    );
    assert!(junk.actions.is_empty(), "confident junk vanishes");
    // The mapping follows the shared rule, never a second threshold.
    assert_eq!(
        classify_verdict("relevant", 0.95, 0.75, 0.45),
        RowKind::Keep
    );
    // The double proves every expected request arrived: one transcript
    // entry per excerpt per leg plus the named-band repeats.
    let seen = stub.seen.lock().unwrap().clone();
    for excerpt in ["PEAKED EXCERPT", "FLAT EXCERPT", "JUNK EXCERPT"] {
        assert!(
            seen.iter().any(|t| t == excerpt || t.ends_with(excerpt)),
            "transcript carries {excerpt}: {seen:?}"
        );
    }
    assert!(stub.sends() >= 6, "six filter legs plus three repeats dial");
    stub.shutdown();
}

#[test]
fn twin_agreement_green_on_frozen_goldens() {
    let goldens = load_goldens().unwrap();
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (gi, pair) in goldens.pairs.iter().enumerate() {
        if pair.control == Some(codanna::decision::Control::Exact) {
            continue;
        }
        match groups.iter_mut().find(|(q, _)| q == &pair.query) {
            Some((_, members)) => members.push(gi),
            None => groups.push((pair.query.clone(), vec![gi])),
        }
    }
    assert!(!groups.is_empty());
    let mut script = Script::new();
    for pair in &goldens.pairs {
        let entry = match pair.expected {
            codanna::decision::Expected::Relevant => relevant_script(),
            codanna::decision::Expected::Irrelevant => irrelevant_script(),
        };
        script.insert(pair.excerpt.clone(), entry);
    }
    let stub = smart_stub(script);
    let legacy = DecideClient::new(&stub.url, "decision", 2000).unwrap();
    let fluent = FluentBackend::new(&stub.url, "decision", 2000);

    let mut rows = 0;
    let mut expected_transcript: Vec<String> = Vec::new();
    for (query, members) in &groups {
        let excerpts: Vec<String> = members
            .iter()
            .map(|gi| goldens.pairs[*gi].excerpt.clone())
            .collect();
        expected_transcript.extend(excerpts.iter().cloned());
        let controls: Vec<bool> = members
            .iter()
            .map(|gi| goldens.pairs[*gi].control.is_some())
            .collect();
        let outcome = twin_agreement(&legacy, &fluent, query, &excerpts, &controls);
        assert!(!outcome.degraded, "twin degraded on {query}");
        assert_eq!(outcome.agreed, outcome.rows, "moves: {:?}", outcome.moves);
        assert!(outcome.control_moves.is_empty(), "controls never move");
        rows += outcome.rows;
    }
    assert!(rows > 0);
    // The transcript proves every judged excerpt arrived at least once
    // per leg; chunking may repeat the count, never reduce it.
    let seen = stub.seen.lock().unwrap().clone();
    for want in &expected_transcript {
        assert!(
            seen.iter().any(|t| t == want || t.ends_with(want)),
            "transcript misses {want:?}"
        );
    }
    assert!(
        stub.sends() >= groups.len() * 2,
        "chunked judging dials at least once per leg per group"
    );
    // Exact controls are never judged: the stub never saw them.
    for pair in &goldens.pairs {
        if pair.control == Some(codanna::decision::Control::Exact) {
            assert!(
                !seen.iter().any(|t| t == &pair.excerpt),
                "exact control judged: {:?}",
                pair.id
            );
        }
    }
    stub.shutdown();
}

#[test]
fn twin_degrades_open_on_fault() {
    let url = dead_stub();
    let legacy = DecideClient::new(&url, "decision", 2000).unwrap();
    let fluent = FluentBackend::new(&url, "decision", 2000);
    let excerpts = vec!["fn f() {}".to_string()];
    let outcome = twin_agreement(&legacy, &fluent, "s", &excerpts, &[false]);
    assert!(outcome.degraded);
    assert!(outcome.moves.is_empty(), "degraded twin claims no moves");
    assert!(outcome.control_moves.is_empty());
    // The shared judge degrades open through the same gate contract.
    let filtered = decision_filter(&fluent, &enforce_config(), "s", &excerpts);
    assert_eq!(filtered.actions.len(), 1);
    assert_eq!(filtered.actions[0].action, RowKind::Keep);
    assert!(filtered.gap_note.is_some());
    assert!(filtered.transport.contains("fluent:degraded"));
}

#[test]
fn fluent_candidate_only_on_remote_leg() {
    let mut remote = Settings::default();
    remote.models.decision.enabled = true;
    remote.models.decision.backend = "remote".to_string();
    remote.models.decision.base_url = "http://127.0.0.1:8100".to_string();
    assert!(FluentBackend::for_settings(&remote).is_some());

    let mut blank = Settings::default();
    blank.models.decision.enabled = true;
    blank.models.decision.backend = "remote".to_string();
    assert!(FluentBackend::for_settings(&blank).is_none());

    let mut local = Settings::default();
    local.models.decision.enabled = true;
    local.models.decision.backend = "local".to_string();
    local.models.decision.local_model = "/models/d".to_string();
    assert!(FluentBackend::for_settings(&local).is_none());
}

#[test]
fn exact_paths_never_enter_the_twin() {
    assert!(!should_gate_query("symbol_id:42"));
    assert!(!should_gate_query("   "));
    assert!(should_gate_query("where is render called"));
}

#[test]
fn adapter_audit_carries_the_triple() {
    let mut script = Script::new();
    script.insert("e".to_string(), relevant_script());
    let stub = smart_stub(script);
    let fluent = FluentBackend::new(&stub.url, "judge", 2000);
    let out = fluent
        .judge("s", &["e".to_string()])
        .expect("adapter judges");
    assert_eq!(out.audit.point, "recall.relevance");
    assert_eq!(out.audit.spec_version, 1);
    assert!(!out.audit.model_fingerprint.is_empty());
    let triage =
        FluentBackend::new(&stub.url, "judge", 2000).with_point(DecisionPoint::TriageClass);
    let out = triage
        .judge("codes: E0", &["e".to_string()])
        .expect("twin judges");
    assert_eq!(out.audit.point, "triage.class");
    assert!(matches!(
        fluent.judge("s", &[]).unwrap().verdicts.as_slice(),
        []
    ));
    stub.shutdown();
}

#[test]
fn adapter_maps_peaked_vs_flat_explicitly() {
    // Peaked and flat distributions keep top-1 mass as confidence; the
    // shared rule (not a second threshold) turns mass into bands.
    let mut script = Script::new();
    script.insert("p".to_string(), relevant_script());
    script.insert("f".to_string(), (100.0, 0.25, 0.35, 0.40));
    let stub = smart_stub(script);
    let fluent = FluentBackend::new(&stub.url, "decision", 2000);
    let peaked = fluent.judge("s", &["p".to_string()]).unwrap();
    let flat = fluent.judge("s", &["f".to_string()]).unwrap();
    assert!((peaked.verdicts[0].confidence - 0.93).abs() < 1e-6);
    assert!((flat.verdicts[0].confidence - 0.40).abs() < 1e-6);
    assert_eq!(peaked.verdicts[0].label, "relevant");
    assert_eq!(flat.verdicts[0].label, "relevant");
    stub.shutdown();
}

fn twin_intent_label(intent: codanna::query::Intent) -> &'static str {
    match intent {
        codanna::query::Intent::Exact => "exact",
        codanna::query::Intent::Definition => "definition",
        codanna::query::Intent::CallerSeeking => "caller_seeking",
        codanna::query::Intent::Conceptual => "conceptual",
        codanna::query::Intent::Orientation => "orientation",
        codanna::query::Intent::Unknown => "unknown",
    }
}

#[test]
fn twin_v1_v2_agree_on_frozen_excerpts() {
    use codanna::decision::{DecisionPoint, load_intent_labels};
    let settings = Settings::default();
    // Frozen labels cover every judged golden and match the live table:
    // routing drift fails here, never silently in v2 states.
    let goldens = load_goldens().unwrap();
    let labels = load_intent_labels().unwrap();
    for pair in &goldens.pairs {
        if pair.control == Some(codanna::decision::Control::Exact) {
            assert!(!labels.contains_key(&pair.id), "exact controls never judge");
            continue;
        }
        let frozen = labels
            .get(&pair.id)
            .unwrap_or_else(|| panic!("unlabeled golden {}", pair.id));
        let live = twin_intent_label(codanna::query::classify(&pair.query).intent);
        assert_eq!(frozen, live, "label drift on {}", pair.id);
    }
    // Same excerpts under both templates: decode is template-independent,
    // so scripted verdicts agree exactly and controls stay silent.
    let mut script = Script::new();
    for pair in &goldens.pairs {
        let entry = match pair.expected {
            codanna::decision::Expected::Relevant => relevant_script(),
            codanna::decision::Expected::Irrelevant => irrelevant_script(),
        };
        script.insert(pair.excerpt.clone(), entry);
    }
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (gi, pair) in goldens.pairs.iter().enumerate() {
        if pair.control == Some(codanna::decision::Control::Exact) {
            continue;
        }
        match groups.iter_mut().find(|(q, _)| q == &pair.query) {
            Some((_, members)) => members.push(gi),
            None => groups.push((pair.query.clone(), vec![gi])),
        }
    }
    let stub = smart_stub(script);
    let v1settings = Settings::default();
    let v1template = DecisionPoint::RecallRelevance
        .spec(&v1settings)
        .prompt_template;
    let v2template = DecisionPoint::relevance_spec_v2(&v1settings).prompt_template;
    assert_ne!(
        v1template, v2template,
        "twin is vacuous on identical templates"
    );
    let v1 = DecideClient::new(&stub.url, "decision", 2000)
        .unwrap()
        .with_template(v1template.clone());
    let v2 = DecideClient::new(&stub.url, "decision", 2000)
        .unwrap()
        .with_template(v2template.clone());
    let mut rows = 0;
    let mut v1_transcript: Vec<String> = Vec::new();
    let mut v2_transcript: Vec<String> = Vec::new();
    for (query, members) in &groups {
        let excerpts: Vec<String> = members
            .iter()
            .map(|gi| goldens.pairs[*gi].excerpt.clone())
            .collect();
        let label = labels
            .get(&goldens.pairs[members[0]].id)
            .expect("group head labeled");
        let v2state = DecisionPoint::relevance_state_v2(label, query);
        let first = v1.judge_batch(query, &excerpts).expect("v1 judges");
        let second = v2.judge_batch(&v2state, &excerpts).expect("v2 judges");
        assert_eq!(first.verdicts.len(), excerpts.len());
        assert_eq!(second.verdicts.len(), excerpts.len());
        v1_transcript.extend(excerpts.iter().cloned());
        v2_transcript.extend(excerpts.iter().cloned());
        for ((gi, one), two) in members
            .iter()
            .zip(first.verdicts.iter())
            .zip(second.verdicts.iter())
        {
            let pair = &goldens.pairs[*gi];
            let want = match pair.expected {
                codanna::decision::Expected::Relevant => "relevant",
                codanna::decision::Expected::Irrelevant => "irrelevant",
            };
            assert_eq!(one.label, want, "v1 serves {}", pair.id);
            assert_eq!(two.label, want, "v2 serves {}", pair.id);
            if pair.control.is_some() {
                assert_eq!(one.label, two.label, "control silence {}", pair.id);
            }
            rows += 1;
        }
    }
    assert!(rows > 0);
    // Independently specified transcript: every judged excerpt arrives
    // under both templates, in group order; chunking may add sends but
    // never drop a question.
    let seen = stub.seen.lock().unwrap().clone();
    for want in v1_transcript.iter().chain(v2_transcript.iter()) {
        assert!(
            seen.iter().any(|t| t == want || t.ends_with(want)),
            "transcript misses {want:?}"
        );
    }
    assert!(
        stub.sends() >= groups.len() * 2,
        "chunked judging dials at least once per template per group"
    );
    let _ = (settings, v1template, v2template);
    stub.shutdown();
}

#[test]
fn chunked_judging_partitions_without_loss() {
    // Twelve long excerpts force the token budget to split one batch
    // into several framed POSTs; the stub serves until told to stop.
    let excerpt = "DependencyGraph stores symbol relationships for traversal. ".repeat(14);
    let excerpts: Vec<String> = (0..12).map(|i| format!("{i:02}: {excerpt}")).collect();
    let mut script = Script::new();
    for body in &excerpts {
        script.insert(body.clone(), relevant_script());
    }
    let stub = smart_stub(script);
    let client = DecideClient::new(&stub.url, "decision", 5_000).expect("client builds");
    let out = client
        .judge_batch("state", &excerpts)
        .expect("chunked batch judges");
    assert_eq!(out.verdicts.len(), excerpts.len(), "every row judged in order");
    assert!(
        out.verdicts.iter().all(|v| v.label == "relevant"),
        "each chunk decodes to the scripted verdict"
    );
    assert!(
        stub.sends() > 1,
        "oversized batch splits into several sends, got {}",
        stub.sends()
    );
    let seen = stub.seen.lock().unwrap().clone();
    assert_eq!(
        seen.len(),
        excerpts.len(),
        "transcript carries one question per excerpt"
    );
    for want in &excerpts {
        assert!(
            seen.iter().any(|t| t == want || t.ends_with(want)),
            "chunked transcript misses entry"
        );
    }
    stub.shutdown();
}

#[test]
#[ignore = "live twin: v1 vs v2 judge through the gateway, read-only"]
fn twin_v1_v2_live_on_frozen_goldens() {
    use codanna::config::Settings as LiveSettings;
    use codanna::decision::{DecisionPoint, load_intent_labels};
    // Repo settings with a decision backend, like the battery harness.
    let settings = match LiveSettings::load() {
        Ok(settings) => settings,
        Err(e) => panic!("live twin needs repo settings.toml: {e}"),
    };
    let resolved = settings
        .models
        .resolved(&settings.semantic_search);
    if !resolved.decision.enabled {
        panic!("live twin needs an enabled [models.decision] record");
    }
    let goldens = load_goldens().unwrap();
    let labels = load_intent_labels().unwrap();
    let v1template = DecisionPoint::RecallRelevance
        .spec(&settings)
        .prompt_template;
    let v2template = DecisionPoint::relevance_spec_v2(&settings).prompt_template;
    let v1 = DecideClient::new(
        &resolved.decision.base_url,
        &resolved.decision.model,
        resolved.decision.timeout_ms,
    )
    .expect("v1 client builds")
    .with_template(v1template);
    let v2 = DecideClient::new(
        &resolved.decision.base_url,
        &resolved.decision.model,
        resolved.decision.timeout_ms,
    )
    .expect("v2 client builds")
    .with_template(v2template);
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (gi, pair) in goldens.pairs.iter().enumerate() {
        if pair.control == Some(codanna::decision::Control::Exact) {
            continue;
        }
        match groups.iter_mut().find(|(q, _)| q == &pair.query) {
            Some((_, members)) => members.push(gi),
            None => groups.push((pair.query.clone(), vec![gi])),
        }
    }
    let mut v1_hits = 0usize;
    let mut v2_hits = 0usize;
    let mut scored = 0usize;
    let mut agreed = 0usize;
    let mut v1_control_fires = 0usize;
    let mut v2_control_fires = 0usize;
    let mut rows: Vec<String> = Vec::new();
    for (query, members) in &groups {
        let excerpts: Vec<String> = members
            .iter()
            .map(|gi| goldens.pairs[*gi].excerpt.clone())
            .collect();
        let label = labels.get(&goldens.pairs[members[0]].id).expect("labeled");
        let v2state = DecisionPoint::relevance_state_v2(label, query);
        let first = v1.judge_batch(query, &excerpts).expect("v1 live judges");
        let second = v2.judge_batch(&v2state, &excerpts).expect("v2 live judges");
        assert_eq!(
            first.verdicts.len(),
            excerpts.len(),
            "v1 complete on {query:?}"
        );
        assert_eq!(
            second.verdicts.len(),
            excerpts.len(),
            "v2 complete on {query:?}"
        );
        for ((gi, one), two) in members
            .iter()
            .zip(first.verdicts.iter())
            .zip(second.verdicts.iter())
        {
            let pair = &goldens.pairs[*gi];
            let want = match pair.expected {
                codanna::decision::Expected::Relevant => "relevant",
                codanna::decision::Expected::Irrelevant => "irrelevant",
            };
            scored += 1;
            if one.label == want {
                v1_hits += 1;
            }
            if two.label == want {
                v2_hits += 1;
            }
            if one.label == two.label {
                agreed += 1;
            }
            let control_v1_ok = pair.control.is_none() || one.label == want;
            let control_v2_ok = pair.control.is_none() || two.label == want;
            if !control_v1_ok {
                v1_control_fires += 1;
            }
            if !control_v2_ok {
                v2_control_fires += 1;
            }
            rows.push(format!(
                "| {} | {} | {} | {} | {} |",
                pair.id,
                want,
                one.label,
                two.label,
                pair.control.is_some()
            ));
        }
    }
    eprintln!("\n| id | want | v1 | v2 | control |");
    eprintln!("|---|---|---|---|---|");
    for row in &rows {
        eprintln!("{row}");
    }
    eprintln!(
        "\nlive twin: v1 {v1_hits}/{scored} v2 {v2_hits}/{scored} agreement {agreed}/{scored} v1_control_fires {v1_control_fires} v2_control_fires {v2_control_fires}"
    );
    // Serving-path bar: v1 (the only serving template) keeps its
    // provenance controls silent, matching the decision-report bars.
    assert_eq!(v1_control_fires, 0, "v1 serving controls stay silent");
    // v2 carries no bar — it measures shadow-only. Its control fires
    // are the falsification evidence the milestone records: the
    // conditioned rubric reads as reasons to say irrelevant.
    if v2_control_fires > 0 || v2_hits < v1_hits {
        eprintln!("verdict: v2 stays shadow (conditioned rubric collapses; no registry entry)");
    } else {
        eprintln!("verdict: v2 meets the promotion bars (nominate for M12 review)");
    }
}

#[test]
#[ignore = "live twin: choice vs score top-1 on frozen excerpts, read-only"]
fn twin_choice_vs_score_live_on_frozen_goldens() {
    use codanna::config::Settings as LiveSettings;
    use codanna::decision::{DecideClient, judge_choice_best};
    // Same groups, same gateway, two verdict shapes: absolute score
    // top-1 (first excerpt labeled relevant) vs relative choice winner.
    // No choice goldens exist, so agreement is reported, not barred;
    // provenance control silence is asserted on both shapes.
    let settings = match LiveSettings::load() {
        Ok(settings) => settings,
        Err(e) => panic!("live twin needs repo settings.toml: {e}"),
    };
    let resolved = settings
        .models
        .resolved(&settings.semantic_search);
    if !resolved.decision.enabled {
        panic!("live twin needs an enabled [models.decision] record");
    }
    let goldens = load_goldens().unwrap();
    let score_client = DecideClient::new(
        &resolved.decision.base_url,
        &resolved.decision.model,
        resolved.decision.timeout_ms,
    )
    .expect("score client builds")
    .with_template(
        DecisionPoint::RecallRelevance
            .spec(&settings)
            .prompt_template,
    );
    let choice_backend = codanna::decision::JudgeBackend::Remote(
        DecideClient::new(
            &resolved.decision.base_url,
            &resolved.decision.model,
            resolved.decision.timeout_ms,
        )
        .expect("choice client builds"),
    );
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (gi, pair) in goldens.pairs.iter().enumerate() {
        if pair.control == Some(codanna::decision::Control::Exact) {
            continue;
        }
        match groups.iter_mut().find(|(q, _)| q == &pair.query) {
            Some((_, members)) => members.push(gi),
            None => groups.push((pair.query.clone(), vec![gi])),
        }
    }
    let mut scored = 0usize;
    let mut agreed = 0usize;
    let mut comparable = 0usize;
    let mut control_fires = 0usize;
    let mut rows: Vec<String> = Vec::new();
    for (query, members) in &groups {
        let excerpts: Vec<String> = members
            .iter()
            .map(|gi| goldens.pairs[*gi].excerpt.clone())
            .collect();
        if excerpts.len() < 2 {
            continue;
        }
        let scored_out = score_client
            .judge_batch(query, &excerpts)
            .expect("score judges");
        let choice_top = judge_choice_best(&choice_backend, &settings, query, &excerpts);
        let score_top = scored_out
            .verdicts
            .iter()
            .position(|v| v.label == "relevant");
        scored += 1;
        let agree = match (score_top, choice_top) {
            (Some(s), Some(c)) => {
                comparable += 1;
                s == c
            }
            (None, _) => true,
            (_, None) => false,
        };
        if agree {
            agreed += 1;
        }
        let mut controls_ok = true;
        for (gi, verdict) in members.iter().zip(scored_out.verdicts.iter()) {
            let pair = &goldens.pairs[*gi];
            if pair.control.is_some() {
                let want = match pair.expected {
                    codanna::decision::Expected::Relevant => "relevant",
                    codanna::decision::Expected::Irrelevant => "irrelevant",
                };
                if verdict.label != want {
                    controls_ok = false;
                }
            }
        }
        if !controls_ok {
            control_fires += 1;
        }
        rows.push(format!(
            "| {} | {:?} | {:?} | {} | {} |",
            query.chars().take(40).collect::<String>(),
            score_top,
            choice_top,
            agree,
            !controls_ok
        ));
    }
    eprintln!("\n| query | score-top1 | choice-top1 | agree | control-fire |");
    eprintln!("|---|---|---|---|---|");
    for row in &rows {
        eprintln!("{row}");
    }
    eprintln!(
        "\nchoice-vs-score: agreement {agreed}/{scored} ({comparable} comparable) control_fires {control_fires}"
    );
    assert_eq!(
        control_fires, 0,
        "provenance controls stay silent on both shapes"
    );
}

const CHOICE_GOLDENS: &str = include_str!("../src/decision/choice_goldens.json");

#[test]
#[ignore = "live choice goldens: winner must be the relevant excerpt, read-only"]
fn choice_goldens_live_agree_with_frozen_winners() {
    use codanna::config::Settings as LiveSettings;
    use codanna::decision::JudgeBackend;
    let settings = match LiveSettings::load() {
        Ok(settings) => settings,
        Err(e) => panic!("live twin needs repo settings.toml: {e}"),
    };
    let resolved = settings
        .models
        .resolved(&settings.semantic_search);
    if !resolved.decision.enabled {
        panic!("live twin needs an enabled [models.decision] record");
    }
    let golden: serde_json::Value = serde_json::from_str(CHOICE_GOLDENS).unwrap();
    assert_eq!(golden["version"], 1);
    let rows = golden["rows"].as_array().expect("choice goldens parse");
    assert!(!rows.is_empty(), "golden set is never empty");
    let backend_of = || {
        JudgeBackend::Remote(
            codanna::decision::DecideClient::new(
                &resolved.decision.base_url,
                &resolved.decision.model,
                resolved.decision.timeout_ms,
            )
            .expect("choice client builds"),
        )
    };
    let mut hits = 0usize;
    let mut stable = 0usize;
    let mut report: Vec<String> = Vec::new();
    for row in rows {
        let query = row["query"].as_str().unwrap();
        let excerpts: Vec<String> = row["excerpts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let want = row["expect"].as_u64().unwrap() as usize;
        let first =
            codanna::decision::judge_choice_best(&backend_of(), &settings, query, &excerpts);
        let second =
            codanna::decision::judge_choice_best(&backend_of(), &settings, query, &excerpts);
        let ok = first == Some(want);
        if ok {
            hits += 1;
        }
        if first == second {
            stable += 1;
        }
        report.push(format!(
            "| {} | {:?} | {:?} | {} |",
            row["id"].as_str().unwrap(),
            first,
            second,
            ok
        ));
    }
    eprintln!("\n| id | run1 | run2 | winner-is-relevant |");
    eprintln!("|---|---|---|---|");
    for line in &report {
        eprintln!("{line}");
    }
    eprintln!(
        "\nchoice goldens: {hits}/{} relevant-wins, {stable}/{} run-stable",
        rows.len(),
        rows.len()
    );
    assert_eq!(
        hits,
        rows.len(),
        "choice floats the relevant excerpt on unambiguous pools"
    );
    assert_eq!(stable, rows.len(), "choice winners are run-stable");
}
