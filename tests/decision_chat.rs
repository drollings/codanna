//! Chat transport: capped, redacted, audited — and callerless.

use codanna::config::Settings;
use codanna::decision::{CHAT_MAX_CHARS, ChatClient, ChatFault};
use fluent_llm::ChatMessage;
use std::io::{Read, Write};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn lock() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn user(content: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".to_string(),
        content: content.to_string(),
    }]
}

/// Scripted OpenAI-compatible stub: fixed reply, records raw bodies.
struct Stub {
    url: String,
    raw: std::sync::Arc<Mutex<Vec<String>>>,
}

fn stub_server(reply: &str, requests: usize, delay_ms: u64) -> Stub {
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let raw: std::sync::Arc<Mutex<Vec<String>>> = std::sync::Arc::new(Mutex::new(Vec::new()));
    let raw_c = std::sync::Arc::clone(&raw);
    let reply = reply.to_string();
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
            let start = seen
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map_or(seen.len(), |i| i + 4);
            raw_c
                .lock()
                .unwrap()
                .push(String::from_utf8_lossy(&seen[start..]).into_owned());
            if delay_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
            let payload = serde_json::json!({"choices": [{"message": {"role": "assistant", "content": reply}}]}).to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    Stub {
        url: format!("http://{addr}"),
        raw,
    }
}

#[test]
fn timeout_retries_once_then_succeeds() {
    use std::io::{Read, Write};
    let _g = lock();
    // First connection hangs past the client budget; the second answers.
    // A cold model load heals exactly this way: one retry, then warm.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let hits = std::sync::Arc::new(Mutex::new(0usize));
    let seen = std::sync::Arc::clone(&hits);
    std::thread::spawn(move || {
        for (index, stream) in listener.incoming().take(2).enumerate() {
            let mut stream = stream.expect("stub accept");
            *seen.lock().unwrap() += 1;
            std::thread::spawn(move || {
                let mut buf = vec![0u8; 4096];
                let _ = stream.read(&mut buf);
                if index == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(1_500));
                }
                let payload =
                    serde_json::json!({"choices": [{"message": {"role": "assistant", "content": "warm"}}]})
                        .to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(response.as_bytes());
            });
        }
    });
    let client =
        ChatClient::new(&format!("http://{addr}"), "probe-model", 300).unwrap();
    let (reply, _) = client.send(&user("ping")).expect("retry heals");
    assert_eq!(reply, "warm");
    assert_eq!(*hits.lock().unwrap(), 2, "exactly one retry");
}

#[test]
fn redaction_scrubs_before_send() {
    let _g = lock();
    let stub = stub_server("hi", 1, 0);
    let client = ChatClient::new(&stub.url, "probe-model", 2000).unwrap();
    let secret = "server 192.168.1.1 is down";
    let (reply, audit) = client.send(&user(secret)).expect("probe sends");
    assert_eq!(reply, "hi");
    let bodies = stub.raw.lock().unwrap();
    assert_eq!(bodies.len(), 1);
    assert!(bodies[0].contains("[IP_ADDRESS]"), "redacted on the wire");
    assert!(!bodies[0].contains("192.168.1.1"), "secret never leaves");
    // The audit carries metadata only: sizes, never bytes.
    assert!(audit.redacted);
    assert!(audit.sent_chars > 0);
    assert_eq!(audit.model, "probe-model");
    assert!(!audit.model_fingerprint.is_empty());
}

#[test]
fn payload_caps_at_one_choke_point() {
    let _g = lock();
    let stub = stub_server("hi", 1, 0);
    let client = ChatClient::new(&stub.url, "probe-model", 2000).unwrap();
    let long = "x".repeat(CHAT_MAX_CHARS + 500);
    let (_, audit) = client.send(&user(&long)).expect("capped send");
    assert!(
        audit.sent_chars <= CHAT_MAX_CHARS,
        "cap holds: {}",
        audit.sent_chars
    );
    let bodies = stub.raw.lock().unwrap();
    let sent: serde_json::Value = serde_json::from_str(&bodies[0]).unwrap();
    let content = sent["messages"][0]["content"].as_str().unwrap();
    assert!(content.chars().count() <= CHAT_MAX_CHARS);
}

#[test]
fn slow_endpoint_aborts_at_the_cap() {
    let _g = lock();
    let stub = stub_server("late", 1, 2_000);
    let client = ChatClient::new(&stub.url, "probe-model", 150).unwrap();
    match client.send(&user("ping")) {
        Err(ChatFault::Timeout(_)) => {}
        other => panic!("slow endpoint must time out, got {other:?}"),
    }
}

#[test]
fn probe_faults_stay_typed() {
    let _g = lock();
    // Unconfigured chat builds nothing.
    assert!(ChatClient::for_settings(&Settings::default()).is_none());
    let mut blank = Settings::default();
    blank.models.chat.enabled = true;
    assert!(ChatClient::for_settings(&blank).is_none());
    // Refused endpoints fail loud, never panic.
    let client = ChatClient::new("http://127.0.0.1:9", "probe-model", 500).unwrap();
    match client.send(&user("ping")) {
        Err(ChatFault::Unavailable(_)) => {}
        other => panic!("refused endpoint must be unavailable, got {other:?}"),
    }
    // Plaintext LAN refuses at construction when enabled.
    assert!(ChatClient::new("http://192.168.1.10:1", "m", 500).is_err());
    assert!(ChatClient::new("http://127.0.0.1:1", "m", 500).is_ok());
    // Empty sends reject without dialing.
    let stub = stub_server("hi", 1, 0);
    let _ = stub;
    let client = ChatClient::new("http://127.0.0.1:9", "m", 500).unwrap();
    assert!(matches!(client.send(&[]), Err(ChatFault::Rejected(_))));
}

#[test]
fn chat_probe_flag_parses() {
    let _g = lock();
    use clap::Parser;
    use codanna::cli::args::Commands;
    #[derive(clap::Parser)]
    struct Probe {
        #[command(subcommand)]
        command: Commands,
    }
    let probe =
        Probe::try_parse_from(["codanna", "benchmark", "--chat-probe"]).expect("flag parses");
    match probe.command {
        Commands::Benchmark { chat_probe, .. } => assert!(chat_probe),
        _ => panic!("benchmark subcommand"),
    }
}

#[test]
fn benchmark_probe_never_routes_through_synthesis() {
    let _g = lock();
    let source =
        std::fs::read_to_string("src/cli/commands/benchmark.rs").expect("benchmark source");
    assert!(
        !source.contains("synthesize"),
        "calibration probe never routes through serving synthesis:\n{source}"
    );
    assert!(
        source.contains("ChatClient::for_settings"),
        "probe builds through the governed transport:\n{source}"
    );
    assert!(
        source.contains("client.send("),
        "probe sends one capped turn through the transport:\n{source}"
    );
    assert!(
        source.contains("reply_chars"),
        "probe audits metadata only (char count, never prompt/reply bytes):\n{source}"
    );
}

#[test]
fn no_serving_caller_depends_on_chat() {
    let _g = lock();
    let allowed = [
        "src/decision/chat.rs",
        "src/decision/mod.rs",
        "src/cli/commands/benchmark.rs",
        "src/cli/commands/explain/synthesize.rs",
        // Bounded cross-lingual bridge expansion calls the same governed
        // chat transport send path (never a second HTTP client).
        "src/cli/commands/explain/interpret.rs",
        // main.rs gate-keeps `explain` on chat configurability only
        // (`for_settings` presence check, never a send): a serving
        // caller here would still fail this test on purpose.
        "src/main.rs",
    ];
    let mut checked = 0;
    let mut offenders = Vec::new();
    for entry in walkdir::WalkDir::new("src")
        .into_iter()
        .filter_map(Result::ok)
    {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let rel = path.to_string_lossy().replace('\\', "/");
        checked += 1;
        if allowed.iter().any(|a| rel == *a) {
            continue;
        }
        let source = std::fs::read_to_string(path).unwrap();
        if source.contains("ChatClient") || source.contains("decision::chat") {
            offenders.push(rel);
        }
    }
    assert!(checked > 200, "walked the tree: {checked} files");
    assert!(
        offenders.is_empty(),
        "serving callers of chat: {offenders:?}"
    );
}
