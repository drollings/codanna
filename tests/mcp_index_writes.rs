//! `force-reindex` containment and stdio-only policy.
//!
//! Facade level (in-process, hermetic): `index_scope_deferred` canonicalizes,
//! selects the longest registered root, and refuses outside scopes without
//! writing. Wire level (spawned binary): the handler maps refusal and
//! malformed input to explicit errors, answers `index-stats` on both
//! transports, and returns `METHOD_NOT_FOUND` for `force-reindex` over HTTP.

use codanna::indexing::facade::IndexFacade;

fn write_alpha(src: &std::path::Path) {
    std::fs::write(
        src.join("alpha.rs"),
        "pub fn inside_target() -> i32 {\n    1\n}\n",
    )
    .expect("write fixture");
}

/// Facade over a workspace whose only registered root is `src/`.
fn indexed_setup() -> (tempfile::TempDir, IndexFacade, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("src");
    std::fs::create_dir_all(&src).expect("create src");
    write_alpha(&src);
    let mut settings = codanna::config::Settings {
        index_path: dir.path().join("index"),
        workspace_root: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    settings
        .add_indexed_path(src.canonicalize().expect("canonical src"))
        .expect("register src");
    let mut facade = IndexFacade::new(std::sync::Arc::new(settings)).expect("facade builds");
    facade.index_directory(&src, true).expect("seed fixture");
    assert!(
        facade.symbol_count() > 0,
        "fixture precondition: symbols indexed"
    );
    (dir, facade, src)
}

fn pending() -> codanna::indexing::pipeline::PendingResolution {
    codanna::indexing::pipeline::PendingResolution::default()
}

#[test]
fn scope_outside_registered_roots_is_refused_without_writing() {
    let (_dir, mut facade, _src) = indexed_setup();
    let outside = tempfile::tempdir().expect("tempdir");
    std::fs::write(outside.path().join("evil.rs"), "pub fn evil() {}\n").expect("write");
    let before = facade.symbol_count();
    let err = facade
        .index_scope_deferred(outside.path(), false, &mut pending())
        .expect_err("outside scope must be refused");
    assert!(
        matches!(err, codanna::IndexError::OutsideIndexedRoots { .. }),
        "typed containment error, got: {err}"
    );
    assert_eq!(
        facade.symbol_count(),
        before,
        "refused scope writes nothing"
    );
}

#[cfg(unix)]
#[test]
fn symlink_inside_root_pointing_outside_is_refused() {
    let (_dir, mut facade, src) = indexed_setup();
    let outside = tempfile::tempdir().expect("tempdir");
    std::fs::write(outside.path().join("evil.rs"), "pub fn evil() {}\n").expect("write");
    let link = src.join("link.rs");
    std::os::unix::fs::symlink(outside.path().join("evil.rs"), &link).expect("symlink");
    let before = facade.symbol_count();
    // Canonicalization resolves the link to its target outside every root.
    let err = facade
        .index_scope_deferred(&link, false, &mut pending())
        .expect_err("escaping symlink must be refused");
    assert!(
        matches!(err, codanna::IndexError::OutsideIndexedRoots { .. }),
        "TOCTOU case refused by target, got: {err}"
    );
    assert_eq!(facade.symbol_count(), before, "refused link writes nothing");
}

#[test]
fn scope_admissibility_agrees_with_discoverable_files() {
    let (_dir, mut facade, src) = indexed_setup();
    let outside = tempfile::tempdir().expect("tempdir");
    let file = src.join("alpha.rs");
    // In-root scopes (root, dir, file) admit; outside scopes do not — the
    // same longest-root rule `discoverable_files` applies.
    let cases: Vec<(std::path::PathBuf, bool)> = vec![
        (src.clone(), true),
        (file.clone(), true),
        (outside.path().to_path_buf(), false),
        (outside.path().join("missing.rs"), false),
    ];
    for (scope, admissible) in &cases {
        // `force` is orthogonal to admissibility; full walks avoid the
        // incremental receipt path (which resolves workspace-relative
        // receipt paths against the process CWD).
        let scope_result = facade.index_scope_deferred(scope, true, &mut pending());
        let scope_ok = scope_result.is_ok();
        if scope_ok != *admissible {
            panic!(
                "containment for {}: got {:?}, want admissible={}",
                scope.display(),
                scope_result.err().map(|e| e.to_string()),
                admissible
            );
        }
        let discoverable = !facade.discoverable_files(scope).is_empty();
        assert_eq!(scope_ok, *admissible, "containment for {}", scope.display());
        assert_eq!(
            discoverable,
            *admissible,
            "discoverable_files agrees for {}",
            scope.display()
        );
    }
    // Resolve the deferred dir walks so the facade stays consistent.
    let _ = file;
}

// ---------------------------------------------------------------------------
// Wire level: spawned binary over stdio and HTTP.
// ---------------------------------------------------------------------------

use serde_json::{Value, json};
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use tempfile::TempDir;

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

fn toml_path_literal(path: &Path) -> String {
    toml::Value::from(path.to_str().expect("path is valid UTF-8")).to_string()
}

fn run_cli(workspace: &Path, args: &[&str]) -> (i32, String, String) {
    let bin = codanna_binary();
    let test_home = workspace.join(".home");
    std::fs::create_dir_all(&test_home).expect("create test home");
    let output = Command::new(&bin)
        .args(args)
        .current_dir(workspace)
        .env("HOME", &test_home)
        .output()
        .expect("run codanna CLI");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

fn seed_workspace() -> TempDir {
    let workspace = TempDir::new().expect("temp dir");
    let src = workspace.path().join("src");
    std::fs::create_dir_all(&src).expect("create src");
    std::fs::write(
        src.join("alpha.rs"),
        "pub fn wire_target() -> i32 {\n    1\n}\n",
    )
    .expect("write fixture");
    let codanna_dir = workspace.path().join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create .codanna");
    let src_abs = src.canonicalize().expect("canonical src");
    let settings = format!(
        "index_path = \".codanna/index\"\n\n[indexing]\nindexed_paths = [{}]\n\n[semantic_search]\nenabled = false\n",
        toml_path_literal(&src_abs)
    );
    std::fs::write(codanna_dir.join("settings.toml"), settings).expect("write settings");
    let (code, stdout, stderr) = run_cli(workspace.path(), &["index", "src", "--no-progress"]);
    assert_eq!(
        code, 0,
        "seed index should succeed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    workspace
}

struct ServeSession {
    child: Child,
    stdin: std::process::ChildStdin,
    rx: Receiver<String>,
}

fn spawn_serve(workspace: &Path) -> ServeSession {
    let bin = codanna_binary();
    let test_home = workspace.join(".home");
    std::fs::create_dir_all(&test_home).expect("create test home");
    let mut child = Command::new(&bin)
        .args(["serve"])
        .current_dir(workspace)
        .env("HOME", &test_home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn serve");
    let stdin = child.stdin.take().expect("child stdin");
    let stdout = child.stdout.take().expect("child stdout");
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if let Ok(line) = line {
                if tx.send(line).is_err() {
                    break;
                }
            } else {
                break;
            }
        }
    });
    ServeSession { child, stdin, rx }
}

fn recv_json(rx: &Receiver<String>) -> Value {
    let line = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("server response before timeout");
    serde_json::from_str(&line).expect("valid JSON-RPC line")
}

fn wait_with_timeout(child: &mut Child, deadline: Duration) {
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().expect("poll child") {
            assert!(status.success(), "serve exits clean, got {status:?}");
            return;
        }
        if start.elapsed() > deadline {
            let _ = child.kill();
            panic!("serve did not exit within {deadline:?} after stdin EOF");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn legacy_handshake(session: &mut ServeSession) {
    writeln!(
        session.stdin,
        "{}",
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "index-writes-test", "version": "0"}
            }
        })
    )
    .expect("write initialize");
    writeln!(
        session.stdin,
        "{}",
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    .expect("write initialized");
    session.stdin.flush().expect("flush handshake");
    let init = recv_json(&session.rx);
    assert_eq!(init["id"], 1, "initialize response id\n{init}");
}

fn custom_call(session: &mut ServeSession, id: i64, method: &str, params: Value) -> Value {
    writeln!(
        session.stdin,
        "{}",
        json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
    )
    .expect("write custom call");
    session.stdin.flush().expect("flush custom call");
    recv_json(&session.rx)
}

fn index_stats_symbols(session: &mut ServeSession, id: i64) -> u64 {
    let resp = custom_call(session, id, "requests/codanna/index-stats", json!({}));
    assert!(
        resp.get("error").is_none(),
        "index-stats answers on stdio\n{resp}"
    );
    resp["result"]["symbols"]
        .as_u64()
        .expect("index-stats carries symbols")
}

#[test]
fn force_reindex_outside_scope_refused_and_index_unchanged() {
    let workspace = seed_workspace();
    let mut session = spawn_serve(workspace.path());
    legacy_handshake(&mut session);
    let before = index_stats_symbols(&mut session, 2);

    let outside = TempDir::new().expect("temp dir");
    let resp = custom_call(
        &mut session,
        3,
        "requests/codanna/force-reindex",
        json!({"paths": [outside.path().to_str().expect("utf8")]}),
    );
    let code = resp["error"]["code"].as_i64().unwrap_or(0);
    assert_eq!(code, -32602, "outside scope is an explicit error\n{resp}");
    assert!(
        resp["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("outside"),
        "refusal names the containment fault\n{resp}"
    );

    let after = index_stats_symbols(&mut session, 4);
    assert_eq!(before, after, "refused scope writes nothing");

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn force_reindex_malformed_paths_is_an_error_not_a_full_reindex() {
    let workspace = seed_workspace();
    let mut session = spawn_serve(workspace.path());
    legacy_handshake(&mut session);
    let before = index_stats_symbols(&mut session, 2);

    // A string where an array belongs: the old `.ok()` coercion escalated
    // this to a full reindex of every root.
    let resp = custom_call(
        &mut session,
        3,
        "requests/codanna/force-reindex",
        json!({"paths": "not-an-array"}),
    );
    let code = resp["error"]["code"].as_i64().unwrap_or(0);
    assert_eq!(code, -32602, "malformed paths is an explicit error\n{resp}");
    assert!(
        resp["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("paths"),
        "error names the offending parameter\n{resp}"
    );

    let after = index_stats_symbols(&mut session, 4);
    assert_eq!(before, after, "malformed input triggers no reindex");

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn force_reindex_mixed_inside_outside_names_outside_and_resolves_prior_roots() {
    // No transactional promise across roots: Phase-1 rows for roots before
    // the refusal are kept, and their deferred work is resolved before the
    // refusal returns; the outside root indexes nothing and the error names
    // it without reporting total success.
    let workspace = seed_workspace();
    let mut session = spawn_serve(workspace.path());
    legacy_handshake(&mut session);

    let src = workspace.path().join("src");
    std::fs::write(
        src.join("callee.rs"),
        "pub fn shared_helper() -> i32 {\n    41\n}\n",
    )
    .expect("write callee");
    std::fs::write(
        src.join("caller.rs"),
        "mod callee;\nuse callee::shared_helper;\npub fn entry_point() -> i32 {\n    shared_helper() + 1\n}\n",
    )
    .expect("write caller");

    let src_abs = src.canonicalize().expect("canonical src");
    let outside = TempDir::new().expect("temp dir");
    let resp = custom_call(
        &mut session,
        2,
        "requests/codanna/force-reindex",
        json!({"paths": [src_abs.to_str().expect("utf8"), outside.path().to_str().expect("utf8")]}),
    );
    let code = resp["error"]["code"].as_i64().unwrap_or(0);
    assert_eq!(code, -32602, "outside scope is an explicit error\n{resp}");
    assert!(
        resp["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("outside"),
        "refusal names the outside root\n{resp}"
    );
    assert!(
        resp.get("result").is_none(),
        "refusal reports no total success\n{resp}"
    );

    // Prior roots were resolved before the refusal: the new cross-file
    // edge is visible instead of stranded in deferred state.
    let callers = custom_call(
        &mut session,
        3,
        "tools/call",
        json!({"name": "find_callers", "arguments": {"name": "shared_helper"}}),
    );
    let text = callers["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("");
    assert!(
        text.contains("entry_point"),
        "prior roots resolved before the refusal\n{callers}"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn force_reindex_partial_failure_names_failed_root() {
    // A file with undecodable bytes fails its scope deterministically
    // (`read_to_string` faults); the sibling valid root still reindexes,
    // and the body names the failed root instead of reporting total success.
    let workspace = seed_workspace();
    let mut session = spawn_serve(workspace.path());
    legacy_handshake(&mut session);

    let src = workspace.path().join("src");
    let src_abs = src.canonicalize().expect("canonical src");
    std::fs::write(src.join("bad.rs"), b"pub fn \xff\xfe broken() {}\n").expect("write bad file");
    let bad_abs = src
        .join("bad.rs")
        .canonicalize()
        .expect("canonical bad file");
    let resp = custom_call(
        &mut session,
        2,
        "requests/codanna/force-reindex",
        json!({"paths": [src_abs.to_str().expect("utf8"), bad_abs.to_str().expect("utf8")]}),
    );
    assert!(
        resp.get("error").is_none(),
        "partial failure answers with a result, not an error\n{resp}"
    );
    let failed = resp["result"]["failed_roots"]
        .as_array()
        .unwrap_or_else(|| panic!("partial body names failed roots\n{resp}"));
    assert!(
        failed.iter().any(|entry| {
            entry
                .get("scope")
                .and_then(|s| s.as_str())
                .is_some_and(|s| s.contains("bad.rs"))
        }),
        "failed body names the failed root\n{resp}"
    );
    assert!(
        resp["result"]["reindexed"].as_u64().is_some()
            && resp["result"]["symbols"].as_u64().is_some(),
        "partial body keeps counts for the successes\n{resp}"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

// ---------------------------------------------------------------------------
// HTTP transport: `force-reindex` is stdio-only, `index-stats` stays.
// ---------------------------------------------------------------------------

static PORT_COUNTER: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

fn serve_port() -> u16 {
    let base = 19100 + (std::process::id() % 1000) as u16;
    let n = PORT_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    base.wrapping_add(n % 500)
}

struct HttpServe {
    child: Child,
    port: u16,
    stderr_path: PathBuf,
}

impl Drop for HttpServe {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_http_serve(workspace: &Path) -> HttpServe {
    let test_home = workspace.join(".home");
    let stderr_path = test_home.join("serve-stderr.log");
    for _ in 0..5 {
        let port = serve_port();
        let stderr_file = std::fs::File::create(&stderr_path).expect("create stderr log");
        let mut child = Command::new(codanna_binary())
            .args(["serve", "--http", "--bind", &format!("127.0.0.1:{port}")])
            .current_dir(workspace)
            .env("HOME", &test_home)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr_file)
            .spawn()
            .expect("spawn serve --http");
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut healthy = false;
        while Instant::now() < deadline {
            if let Ok(mut stream) = std::net::TcpStream::connect_timeout(
                &"127.0.0.1"
                    .parse()
                    .map(|ip| std::net::SocketAddr::new(ip, port))
                    .expect("addr"),
                Duration::from_millis(200),
            ) {
                use std::io::Write;
                let _ = stream
                    .write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n");
                let mut buf = [0u8; 64];
                use std::io::Read;
                stream
                    .set_read_timeout(Some(Duration::from_millis(500)))
                    .ok();
                if stream
                    .read(&mut buf)
                    .is_ok_and(|n| String::from_utf8_lossy(&buf[..n]).contains("200"))
                {
                    healthy = true;
                    break;
                }
            }
            if let Ok(Some(_)) = child.try_wait() {
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        if healthy {
            return HttpServe {
                child,
                port,
                stderr_path,
            };
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    panic!("serve --http did not become healthy after port retries");
}

fn stateless_meta() -> Value {
    json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {}
    })
}

fn try_payload(text: &str) -> Option<String> {
    for line in text.lines() {
        let line = line.strip_prefix("data: ").unwrap_or(line).trim();
        if line.starts_with('{') && serde_json::from_str::<Value>(line).is_ok() {
            return Some(line.to_string());
        }
    }
    None
}

/// The per-process bearer token the server prints once at startup.
/// The harness never hardcodes a credential.
fn serve_token(serve: &HttpServe) -> String {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Ok(text) = std::fs::read_to_string(&serve.stderr_path) {
            for line in text.lines() {
                if let Some(secret) =
                    line.strip_prefix("MCP bearer token (printed once at startup): ")
                {
                    let secret = secret.trim().to_string();
                    assert!(!secret.is_empty(), "printed token is not empty");
                    return secret;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "server did not print its bearer token within 20s"
        );
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn http_post(port: u16, token: &str, method: &str, params: Value) -> (u16, String) {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params,
    })
    .to_string();
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return (0, String::new());
    };
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("read timeout");
    let req = format!(
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nMcp-Method: {method}\r\nMCP-Protocol-Version: 2026-07-28\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return (0, String::new());
    }
    let mut raw = Vec::new();
    let mut buf = [0u8; 8192];
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(_) => break,
        }
        let text = String::from_utf8_lossy(&raw).to_string();
        if try_payload(&text).is_some() {
            let status = text
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|code| code.parse().ok())
                .unwrap_or(0);
            return (status, try_payload(&text).unwrap_or_default());
        }
        if Instant::now() >= deadline {
            break;
        }
    }
    let text = String::from_utf8_lossy(&raw).to_string();
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    (status, text)
}

#[test]
fn force_reindex_over_http_is_method_not_found() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);
    let params = json!({ "_meta": stateless_meta() });
    let (_status, payload) =
        http_post(serve.port, &token, "requests/codanna/force-reindex", params);
    let value: Value =
        serde_json::from_str(&payload).unwrap_or_else(|_| panic!("HTTP payload parses\n{payload}"));
    // The payload may be the raw error object or a full JSON-RPC envelope.
    let code = value
        .get("error")
        .and_then(|error| error.get("code"))
        .and_then(serde_json::Value::as_i64)
        .or_else(|| value.get("code").and_then(serde_json::Value::as_i64))
        .unwrap_or(0);
    assert_eq!(
        code, -32601,
        "force-reindex over HTTP is METHOD_NOT_FOUND\n{payload}"
    );
}

#[test]
fn index_stats_answers_over_http() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);
    let params = json!({ "_meta": stateless_meta() });
    let (_status, payload) = http_post(serve.port, &token, "requests/codanna/index-stats", params);
    let value: Value =
        serde_json::from_str(&payload).unwrap_or_else(|_| panic!("HTTP payload parses\n{payload}"));
    let symbols = value
        .get("result")
        .and_then(|result| result.get("symbols"))
        .and_then(serde_json::Value::as_u64)
        .or_else(|| value.get("symbols").and_then(serde_json::Value::as_u64));
    assert!(
        symbols.is_some_and(|count| count >= 1),
        "index-stats stays on all transports\n{payload}"
    );
}
