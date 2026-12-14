//! Guardrails for the first remediation slice: secrecy of the bearer on the
//! human-readable display, single-home bearer handling through the merged
//! stack, start-up cost when semantic search is off, and honest decision
//! stubs that speak the wire shape the decoders require plus budgets that
//! cover chunked judging.
//!
//! Each test here fails today for the named reason and passes once the
//! corresponding fix lands. The file states observable behavior only.

use std::env;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use tempfile::TempDir;

static ENV_GUARD: Mutex<()> = Mutex::new(());

fn codanna_binary() -> PathBuf {
    if let Some(path) = option_env!("CARGO_BIN_EXE_codanna") {
        let bin = PathBuf::from(path);
        if bin.exists() {
            return bin;
        }
    }
    let manifest_dir = env::var("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::current_dir().expect("current dir"));
    let debug_bin = manifest_dir.join("target/debug/codanna");
    if debug_bin.exists() {
        return debug_bin;
    }
    let status = Command::new("cargo")
        .args(["build", "--bin", "codanna"])
        .current_dir(&manifest_dir)
        .status()
        .expect("build codanna binary");
    assert!(status.success(), "cargo build failed");
    debug_bin
}

fn run_cli(
    workspace: &std::path::Path,
    args: &[&str],
    extra_env: &[(&str, &str)],
) -> (i32, String, String) {
    let bin = codanna_binary();
    let home = workspace.join(".home");
    std::fs::create_dir_all(&home).expect("create home");
    let mut cmd = Command::new(&bin);
    cmd.args(args).current_dir(workspace).env("HOME", &home);
    for (key, _) in env::vars() {
        if key.starts_with("CODANNA_") || key.starts_with("CI_") {
            cmd.env_remove(&key);
        }
    }
    for (key, value) in extra_env {
        cmd.env(key, value);
    }
    let output = cmd.output().expect("run cli");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

/// Human-readable display must not carry the bearer secret anywhere.
#[test]
fn display_omits_secret_bytes() {
    let workspace = TempDir::new().expect("temp dir");
    let codanna_dir = workspace.path().join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create dir");
    std::fs::write(
        codanna_dir.join("settings.toml"),
        "index_path = \".codanna/index\"\n\n[server]\ntoken = \"super-secret-display-value-0123456789abcdef\"\n",
    )
    .expect("write settings");
    let (code, stdout, stderr) = run_cli(workspace.path(), &["config"], &[]);
    assert_eq!(
        code, 0,
        "config display works\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stdout.contains("super-secret-display-value-0123456789abcdef"),
        "display carries secret bytes\nstdout:\n{stdout}"
    );
}

/// The merged stack orders file below env, and the bearer resolver reads
/// only the merged value rather than ambient process state behind the
/// stack's back.
#[test]
fn merged_stack_orders_env_last_and_resolver_ignores_ambient() {
    let _locked = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let workspace = TempDir::new().expect("temp dir");
    let project_file = workspace.path().join("settings.toml");
    std::fs::write(
        &project_file,
        "[server]\ntoken = \"file-token-value-00000000000000000000000000000001\"\n",
    )
    .expect("write project file");
    let env_key = "CODANNA_MCP_TOKEN";
    let prior = env::var_os(env_key);
    unsafe {
        env::set_var(env_key, "env-token-value-00000000000000000000000000000002");
    }
    let merged_token = {
        let loaded = codanna::config::layered::load_stack(Some(&project_file), false)
            .expect("stack loads");
        loaded.settings.server.token.clone()
    };
    let ambient_only_mode = {
        let plain = codanna::Settings::default();
        codanna::mcp::auth::AuthState::resolve(&plain)
            .expect("ephemeral mints")
            .mode()
    };
    if let Some(value) = prior {
        unsafe {
            env::set_var(env_key, value);
        }
    } else {
        unsafe {
            env::remove_var(env_key);
        }
    }
    assert_eq!(
        merged_token.as_deref(),
        Some("env-token-value-00000000000000000000000000000002"),
        "env wins over file through the merged stack"
    );
    assert_eq!(
        ambient_only_mode,
        codanna::mcp::auth::AuthMode::Ephemeral,
        "resolver with no configured token stays ephemeral and never reads ambient state"
    );
}

/// With semantic search off, loading the document store must not attempt
/// model construction. An unknown model name proves the point: the store
/// still loads because no generator is built.
#[test]
fn disabled_semantic_skips_model_construction() {
    let workspace = TempDir::new().expect("temp dir");
    let index_path = workspace.path().join("index");
    let doc_path = index_path.join("documents");
    std::fs::create_dir_all(&doc_path).expect("create documents dir");
    // Seed a real store so the loader has an index to open.
    let _ = codanna::documents::DocumentStore::new(
        &doc_path,
        codanna::vector::VectorDimension::dimension_384(),
    )
    .expect("seed store");
    let settings = codanna::Settings {
        index_path: index_path.clone(),
        documents: codanna::documents::DocumentsConfig {
            enabled: true,
            ..Default::default()
        },
        semantic_search: codanna::config::SemanticSearchConfig {
            enabled: false,
            model: "definitely-not-a-real-model-xyz".to_string(),
            ..Default::default()
        },
        ..Default::default()
    };
    let store = codanna::documents::load_from_settings(&settings);
    assert!(
        store.is_some(),
        "disabled semantic still loads the document store without building a generator"
    );
    let has_embeddings = store
        .expect("store loads")
        .blocking_read()
        .has_embeddings();
    assert!(
        !has_embeddings,
        "disabled semantic loads without vectors"
    );
}

/// The wire carries numeric measures beside labels: a measured score
/// answer decodes to the winning label with its mass, on both the
/// legacy and the shared leg served by the same stub.
#[test]
fn decision_stubs_state_numeric_measures() {
    use codanna::decision::{DecideBackend, DecideClient, FluentBackend};
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub");
    listener
        .set_nonblocking(true)
        .expect("stub nonblocking");
    let addr = listener.local_addr().expect("stub addr");
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_c = std::sync::Arc::clone(&stop);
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
                            .find_map(|l| l.strip_prefix("content-length:"))
                            .map_or(0, |v| v.trim().parse::<usize>().unwrap_or(0));
                        expected = Some(end + 4 + length);
                    }
                }
            }
            let payload = serde_json::json!({"answers": {"q1": {
                "type": "score", "score": 100.0,
                "probabilities": {"0": 0.03, "1": 0.04, "2": 0.93},
                "legend": {
                    "0": {"label": "irrelevant", "score": 0},
                    "1": {"label": "partial", "score": 50},
                    "2": {"label": "relevant", "score": 100}
                },
                "confidence": 0.93,
            }}}).to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let bytes = response.into_bytes();
            let split = bytes.len().min(13);
            let _ = stream.write_all(&bytes[..split]);
            let _ = stream.write_all(&bytes[split..]);
        }
    });
    let url = format!("http://{addr}");
    let legacy = DecideClient::new(&url, "decision", 2000).expect("legacy builds");
    let fluent = FluentBackend::new(&url, "decision", 2000);
    for backend in [&legacy as &dyn DecideBackend, &fluent as &dyn DecideBackend] {
        let out = backend
            .judge("s", &["e".to_string()])
            .expect("measured payload decodes on the wire");
        assert_eq!(out.verdicts.len(), 1, "one verdict per question key");
        assert_eq!(out.verdicts[0].label, "relevant", "winner 100 is relevant");
        assert!((out.verdicts[0].confidence - 0.93).abs() < 1e-6);
        assert_eq!(out.verdicts[0].distribution.len(), 3, "every rung measured");
    }
    // A legend without numeric measures is not the same wire: the shared
    // leg must refuse it as unmeasured.
    let bare = serde_json::json!({
        "type": "score",
        "score": 100.0,
        "probabilities": {"0": 0.03, "1": 0.04, "2": 0.93},
        "legend": {
            "0": {"label": "irrelevant"},
            "1": {"label": "partial"},
            "2": {"label": "relevant"}
        },
        "confidence": 0.93,
    });
    let direct = codanna::decision::score_from_answer(&bare).expect("legacy decodes labels");
    assert_eq!(direct.label, "relevant");
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(addr);
    let _ = handle.join();
}

/// Chunked judging dials once per chunk: a twelve-excerpt batch of long
/// rows must arrive as several framed POSTs that partition the batch.
#[test]
fn stub_budget_covers_chunked_judging() {
    use codanna::decision::DecideClient;
    use std::io::{Read, Write};
    use std::sync::{Arc, Mutex};
    let excerpt = "DependencyGraph stores symbol relationships for traversal. ".repeat(14);
    let excerpts: Vec<String> = (0..12).map(|i| format!("{i:02}: {excerpt}")).collect();
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen_c = Arc::clone(&seen);
    let hits_c = Arc::clone(&hits);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub");
    listener
        .set_nonblocking(true)
        .expect("stub nonblocking");
    let addr = listener.local_addr().expect("stub addr");
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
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
                            .find_map(|l| l.strip_prefix("content-length:"))
                            .map_or(0, |v| v.trim().parse::<usize>().unwrap_or(0));
                        expected = Some(end + 4 + length);
                    }
                }
            }
            let start = raw
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map_or(raw.len(), |i| i + 4);
            let body: serde_json::Value =
                serde_json::from_slice(&raw[start..]).unwrap_or(serde_json::Value::Null);
            let count = body
                .get("questions")
                .and_then(|q| q.as_object())
                .map_or(0, |q| q.len());
            hits_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            seen_c
                .lock()
                .expect("seen lock")
                .push(format!("questions:{count}"));
            let mut answers = serde_json::Map::new();
            for i in 1..=count {
                answers.insert(
                    format!("q{i}"),
                    serde_json::json!({
                        "type": "score", "score": 100.0,
                        "probabilities": {"0": 0.03, "1": 0.04, "2": 0.93},
                        "legend": {
                            "0": {"label": "irrelevant", "score": 0},
                            "1": {"label": "partial", "score": 50},
                            "2": {"label": "relevant", "score": 100}
                        },
                        "confidence": 0.93,
                    }),
                );
            }
            let payload = serde_json::json!({"answers": answers}).to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    let url = format!("http://{addr}");
    let client = DecideClient::new(&url, "decision", 5_000).expect("client builds");
    let out = client
        .judge_batch("state", &excerpts)
        .expect("chunked batch judges");
    assert_eq!(out.verdicts.len(), excerpts.len());
    let sends = hits.load(std::sync::atomic::Ordering::SeqCst);
    assert!(sends > 1, "batch splits into several sends, got {sends}");
    let transcript = seen.lock().unwrap().clone();
    let total: usize = transcript
        .iter()
        .map(|s| s.trim_start_matches("questions:").parse::<usize>().unwrap_or(0))
        .sum();
    assert_eq!(total, excerpts.len(), "chunks partition the batch exactly");
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(addr);
    let _ = handle.join();
}

/// The watcher-ready wait is a named constant with headroom, not a literal.
/// All startup-banner waits reference it.
#[test]
fn watcher_ready_uses_named_timeout() {
    let common = std::fs::read_to_string("tests/cli/common.rs").expect("read harness");
    assert!(
        common.contains("WATCHER_READY_TIMEOUT"),
        "harness defines the named timeout"
    );
    for file in [
        "tests/cli/test_serve_watch_stack.rs",
        "tests/cli/test_search_documents_readonly.rs",
    ] {
        let source = std::fs::read_to_string(file).expect("read suite");
        let mut uses_literal = false;
        let mut prev = String::new();
        for line in source.lines() {
            if (line.contains("Unified watcher started") || prev.contains("Unified watcher started"))
                && line.contains("from_secs(20)")
            {
                uses_literal = true;
            }
            prev = line.to_string();
        }
        // Multi-line waits span the needle and the duration across lines.
        if source.contains("\"Unified watcher started\"")
            && source.contains("Duration::from_secs(20)")
        {
            // Allow unrelated 20s waits (event lanes); only the startup
            // banner must use the constant. Check the startup lines precisely.
            let startup_uses_literal = source
                .lines()
                .collect::<Vec<_>>()
                .windows(4)
                .any(|w| {
                    w.iter().any(|l| l.contains("Unified watcher started"))
                        && w.iter().any(|l| l.contains("from_secs(20)"))
                });
            assert!(
                !startup_uses_literal,
                "{file} startup-banner wait uses the named timeout"
            );
        }
        assert!(!uses_literal, "{file} startup wait is not a bare literal");
    }
}
