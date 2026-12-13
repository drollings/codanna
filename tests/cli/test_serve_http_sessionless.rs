//! Streamable HTTP serves both protocol generations on rmcp 3.x:
//! 2026-07-28 requests run sessionless (no `Mcp-Session-Id` minted);
//! legacy clients keep protocol sessions through the deprecation
//! window. SSE responses carry no event ids (resumability removed).

use serde_json::{Value, json};
use std::env;
use std::io::Read;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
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

    let debug_bin = if cfg!(windows) {
        manifest_dir.join("target/debug/codanna.exe")
    } else {
        manifest_dir.join("target/debug/codanna")
    };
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

fn write_fixture(workspace: &Path) {
    let src = workspace.join("src");
    std::fs::create_dir_all(&src).expect("create src dir");
    std::fs::write(
        src.join("alpha.rs"),
        r#"
pub fn http_target() -> i32 {
    1
}
"#,
    )
    .expect("write fixture");
}

fn write_settings(workspace: &Path) {
    let codanna_dir = workspace.join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create .codanna");

    let src_abs = workspace
        .join("src")
        .canonicalize()
        .expect("src dir should exist and be resolvable");
    let src_path = crate::common::toml_path_literal(&src_abs);

    let settings = format!(
        r#"
index_path = ".codanna/index"

[indexing]
indexed_paths = [{src_path}]

[semantic_search]
enabled = false
"#
    );

    std::fs::write(codanna_dir.join("settings.toml"), settings).expect("write settings");
}

fn seed_workspace() -> TempDir {
    let workspace = TempDir::new().expect("temp dir");
    write_fixture(workspace.path());
    write_settings(workspace.path());
    let test_home = workspace.path().join(".home");
    std::fs::create_dir_all(&test_home).expect("create test home");
    let status = Command::new(codanna_binary())
        .args(["index", "src", "--no-progress"])
        .current_dir(workspace.path())
        .env("HOME", &test_home)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run seed index");
    assert!(status.success(), "seed index should succeed");
    workspace
}

/// Unique port per server, no bind-then-drop race. An atomic counter off a
/// pid-scoped base hands each `spawn_http_serve` a distinct candidate;
/// the spawn loop retries on `Address already in use` instead of failing
/// the suite on a collision.
static PORT_COUNTER: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

fn serve_port() -> u16 {
    let base = 18100 + (std::process::id() % 1000) as u16;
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
    // Retry on port conflicts: a stale TIME_WAIT or a parallel test
    // binary may hold the candidate. Five distinct candidates is ample;
    // anything else is a real startup failure.
    for _ in 0..5 {
        let port = serve_port();
        let stderr_file = std::fs::File::create(&stderr_path).expect("create stderr log");
        let child = Command::new(codanna_binary())
            .args(["serve", "--http", "--bind", &format!("127.0.0.1:{port}")])
            .current_dir(workspace)
            .env("HOME", &test_home)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr_file)
            .spawn()
            .expect("spawn serve --http");

        let mut serve = HttpServe {
            child,
            port,
            stderr_path: stderr_path.clone(),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let (status, _, _) = http_request(serve.port, "GET", "/health", &[], None);
            if status == 200 {
                return serve;
            }
            if Instant::now() >= deadline {
                break;
            }
            // The child may have exited (port conflict, bad config):
            // stop polling a dead server and try the next candidate.
            if let Ok(Some(_)) = serve.child.try_wait() {
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        // Reap before retrying so a conflicting holder is not left running.
        let _ = serve.child.kill();
        let _ = serve.child.wait();
        let stderr = std::fs::read_to_string(&serve.stderr_path).unwrap_or_default();
        if !stderr.contains("Address already in use")
            && !stderr.contains("address already in use")
            && !stderr.contains("error")
        {
            // Not a conflict — still retry (the next candidate is free),
            // but keep the log for the final panic below.
        }
    }
    panic!("serve --http did not become healthy after port retries");
}

/// Read the per-process bearer token the server prints once at startup.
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

fn serve_stderr(serve: &HttpServe) -> String {
    std::fs::read_to_string(&serve.stderr_path).unwrap_or_default()
}

/// HTTP exchange via the shared client library (`reqwest`), not a second
/// hand-rolled HTTP parser. Chunked framing, content-length handling, and
/// connection reuse are hyper's job; the harness only maps the response
/// into the `(status, head, body)` shape the assertions already use.
/// `head` renders the status line plus response headers so the existing
/// `header_value` helper keeps working.
fn http_request(
    port: u16,
    method: &str,
    path: &str,
    headers: &[(String, String)],
    body: Option<&str>,
) -> (u16, String, String) {
    // `rustls-no-provider` leaves provider selection to the binary:
    // install the ring provider once for the harness client (plain HTTP
    // in these tests, but the builder still requires a provider).
    static CRYPTO_ONCE: std::sync::Once = std::sync::Once::new();
    CRYPTO_ONCE.call_once(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("reqwest client builds");
    let url = format!("http://127.0.0.1:{port}{path}");
    let mut builder = match method {
        "GET" => client.get(&url),
        "POST" => client.post(&url),
        "DELETE" => client.delete(&url),
        _ => panic!("harness only speaks GET/POST/DELETE, got {method}"),
    };
    for (k, v) in headers {
        builder = builder.header(k.as_str(), v.as_str());
    }
    if let Some(text) = body {
        builder = builder.body(text.to_string());
    }
    let response = match builder.send() {
        Ok(r) => r,
        Err(e) => {
            // Connection refused while the server starts, or a hung server
            // that never answers: surface as status 0 and let the caller's
            // assertion fail loudly, never as a silent pass.
            return (0, String::new(), format!("request failed: {e}"));
        }
    };
    let status = response.status().as_u16();
    let mut head = format!("HTTP/1.1 {status}\n");
    for (k, v) in response.headers() {
        head.push_str(&format!("{}: {}\n", k, v.to_str().unwrap_or("")));
    }
    let text = response.text().unwrap_or_default();
    (status, head, text)
}

/// Raw SSE reader for streams that never EOF (subscriptions, hung-server
/// probes): read until the chunk terminator, never past it. A read timeout
/// is a hard failure — the harness panics instead of returning a partial
/// body that a later assertion might mistake for a pass.
fn read_until_chunk_terminator(stream: &mut TcpStream) -> Vec<u8> {
    use std::io::Read;
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => panic!("stream closed before the chunk terminator"),
            Ok(n) => {
                raw.extend_from_slice(&buf[..n]);
                if raw.windows(7).any(|w| w == b"\r\n0\r\n\r\n") {
                    return raw;
                }
                // Bound the buffering: a hung server that emits one frame
                // and then stalls hits the read timeout below, which is
                // the hard failure this helper exists for.
                assert!(
                    raw.len() < 4 * 1024 * 1024,
                    "stream exceeded 4 MiB without a chunk terminator"
                );
            }
            Err(e) => panic!("read timeout or failure waiting for chunk terminator: {e}"),
        }
    }
}

/// ASCII-case-insensitive header lookup preserving the value's case.
fn header_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.trim().eq_ignore_ascii_case(name).then_some(v.trim())
    })
}

fn mcp_headers(token: &str, method: &str, extra: &[(&str, &str)]) -> Vec<(String, String)> {
    let mut h = vec![
        ("Authorization".to_string(), format!("Bearer {token}")),
        ("Content-Type".to_string(), "application/json".to_string()),
        (
            "Accept".to_string(),
            "application/json, text/event-stream".to_string(),
        ),
        ("Mcp-Method".to_string(), method.to_string()),
    ];
    h.extend(extra.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    h
}

/// Extract the first JSON-RPC payload from a response body that may be
/// SSE-framed (`data: {...}`) or plain JSON.
fn try_response_payload(body: &str) -> Option<Value> {
    for line in body.lines() {
        if let Some(rest) = line.strip_prefix("data: ") {
            if let Ok(v) = serde_json::from_str(rest) {
                return Some(v);
            }
        }
    }
    for line in body.lines() {
        if line.trim_start().starts_with('{') {
            if let Ok(v) = serde_json::from_str(line.trim_start()) {
                return Some(v);
            }
        }
    }
    None
}

fn response_payload(body: &str) -> Value {
    try_response_payload(body)
        .unwrap_or_else(|| panic!("no JSON-RPC payload in response body:\n{body}"))
}

fn stateless_meta() -> Value {
    json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {}
    })
}

/// The tool set the server advertises. Assertions name the set instead of
/// hardcoding a count, so a new tool fails the message with its name
/// instead of a bare number mismatch.
fn expected_tool_names() -> Vec<&'static str> {
    vec![
        "analyze_impact",
        "explain",
        "find_callers",
        "find_symbol",
        "get_calls",
        "get_index_info",
        "search_documents",
        "search_symbols",
        "semantic_search_docs",
        "semantic_search_with_context",
    ]
}

fn assert_tool_set(tools: &[Value], context: &str) {
    let mut names: Vec<String> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_string))
        .collect();
    names.sort();
    let mut expected: Vec<String> = expected_tool_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    expected.sort();
    assert_eq!(
        names, expected,
        "tool set mismatch ({context}): got {names:?}, want {expected:?}"
    );
}

/// A 2026-07-28 client POSTs `tools/list` with per-request `_meta` and
/// the `Mcp-Method` header. The request succeeds without any session:
/// no `Mcp-Session-Id` is minted.
#[test]
fn serve_http_stateless_request_without_session() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": { "_meta": stateless_meta() }
    })
    .to_string();

    let (status, head, resp_body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(&body),
    );

    assert_eq!(status, 200, "stateless POST succeeds\nhead:\n{head}");
    assert!(
        header_value(&head, "mcp-session-id").is_none(),
        "no session is minted for a 2026-07-28 request\nhead:\n{head}"
    );

    let payload = response_payload(&resp_body);
    let tools = payload["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("stateless tools/list returns tools\n{payload}"));
    assert_tool_set(tools, "stateless tools/list");
    assert!(
        tools.iter().any(|t| t["name"] == "explain"),
        "explain is served sessionless\n{payload}"
    );
    // SSE responses carry event-stream framing, not plain JSON.
    assert!(
        header_value(&head, "content-type").is_some_and(|v| v.contains("text/event-stream")),
        "tools/list answers as SSE\nhead:\n{head}"
    );
    assert!(
        header_value(&head, "transfer-encoding").is_some_and(|v| v.contains("chunked")),
        "SSE answers are chunked\nhead:\n{head}"
    );
}

/// A legacy client completes the initialize handshake, receives an
/// `Mcp-Session-Id`, and keeps working through the deprecation window.
#[test]
fn serve_http_legacy_client_keeps_session() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    let init = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "http-legacy-test", "version": "0"}
        }
    })
    .to_string();

    let (status, head, body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(&token, "initialize", &[]),
        Some(&init),
    );
    assert_eq!(status, 200, "legacy initialize succeeds\nhead:\n{head}");
    let payload = response_payload(&body);
    assert!(
        payload["result"]["serverInfo"]["name"].is_string(),
        "initialize result carries serverInfo\n{payload}"
    );
    let sid = header_value(&head, "mcp-session-id")
        .unwrap_or_else(|| panic!("legacy initialize mints a session\nhead:\n{head}"))
        .to_string();

    let initialized = json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string();
    let (status, _, _) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "notifications/initialized",
            &[("Mcp-Session-Id", &sid)],
        ),
        Some(&initialized),
    );
    assert!(
        status == 200 || status == 202,
        "initialized notification accepted, got {status}"
    );

    let list = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).to_string();
    let (status, head, body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(&token, "tools/list", &[("Mcp-Session-Id", &sid)]),
        Some(&list),
    );
    assert_eq!(status, 200, "legacy tools/list succeeds\nhead:\n{head}");
    let payload = response_payload(&body);
    let tools = payload["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("legacy tools/list returns tools\n{payload}"));
    assert_tool_set(tools, "legacy session tools/list");
}

/// Resumability is gone from the transport: response frames carry no
/// SSE event ids (nothing for `Last-Event-ID` to reference), and a
/// request re-issued under a new JSON-RPC id succeeds as a fresh
/// request.
#[test]
fn serve_http_no_event_ids_and_reissue_succeeds() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    let request = |id: u64| {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/list",
            "params": { "_meta": stateless_meta() }
        })
        .to_string()
    };

    let (status, _, body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(&request(1)),
    );
    assert_eq!(status, 200);
    assert!(
        !body.lines().any(|l| l.trim_start().starts_with("id:")),
        "response frames must carry no SSE event ids\n{body}"
    );

    let (status, _, body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(&request(2)),
    );
    assert_eq!(status, 200, "re-issued request succeeds as fresh");
    let payload = response_payload(&body);
    assert_eq!(
        payload["id"], 2,
        "response answers the re-issued id\n{payload}"
    );
    let tools = payload["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("re-issue serves tools\n{payload}"));
    assert_tool_set(tools, "re-issued tools/list");
}

/// A 2026-07-28 request (generation named by the header) whose params
/// carry no `_meta` is refused per-request with InvalidParams (-32602);
/// the server keeps serving on the same port.
#[test]
fn serve_http_stateless_missing_meta_invalid_params() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {}
    })
    .to_string();

    let (_, _, resp_body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(&body),
    );
    let payload = response_payload(&resp_body);
    assert_eq!(
        payload["error"]["code"], -32602,
        "missing per-request _meta is InvalidParams\n{payload}"
    );

    let good = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": { "_meta": stateless_meta() }
    })
    .to_string();
    let (status, _, resp_body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(&good),
    );
    assert_eq!(status, 200, "server keeps serving after the refusal");
    let payload = response_payload(&resp_body);
    let tools = payload["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("well-formed request serves tools\n{payload}"));
    assert_tool_set(tools, "post-refusal tools/list");
}

/// A stateless request carrying `_meta` but no `MCP-Protocol-Version`
/// header is refused with the missing-header code (-32020); the server
/// keeps serving on the same port.
#[test]
fn serve_http_stateless_missing_protocol_header_coded() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": { "_meta": stateless_meta() }
    })
    .to_string();

    let (_, _, resp_body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(&token, "tools/list", &[]),
        Some(&body),
    );
    let payload = response_payload(&resp_body);
    assert_eq!(
        payload["error"]["code"], -32020,
        "missing MCP-Protocol-Version header is the coded refusal\n{payload}"
    );

    let good = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": { "_meta": stateless_meta() }
    })
    .to_string();
    let (status, _, resp_body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(&good),
    );
    assert_eq!(status, 200, "server keeps serving after the refusal");
    let payload = response_payload(&resp_body);
    let tools = payload["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("well-formed request serves tools\n{payload}"));
    assert_tool_set(tools, "post-header-refusal tools/list");
}

/// No bearer is a 401 carrying `WWW-Authenticate` and a body naming the
/// auth mode; the printed per-process token is a 200. No credential is
/// ever hardcoded in the harness.
#[test]
fn auth_mode_unauthorized_without_bearer_authorized_with_token() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());

    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": { "_meta": stateless_meta() }
    })
    .to_string();
    let headers = vec![
        ("Content-Type".to_string(), "application/json".to_string()),
        (
            "Accept".to_string(),
            "application/json, text/event-stream".to_string(),
        ),
        ("Mcp-Method".to_string(), "tools/list".to_string()),
        ("MCP-Protocol-Version".to_string(), "2026-07-28".to_string()),
    ];
    let (status, head, resp_body) = http_request(serve.port, "POST", "/mcp", &headers, Some(&body));
    assert_eq!(status, 401, "no bearer is unauthorized\nhead:\n{head}");
    let www = header_value(&head, "www-authenticate")
        .unwrap_or_else(|| panic!("401 carries WWW-Authenticate\nhead:\n{head}"));
    assert!(
        www.contains("Bearer") && www.contains("invalid_token"),
        "challenge names the scheme and error: {www}"
    );
    assert!(
        resp_body.contains("codanna_auth_mode") || resp_body.contains("Auth mode"),
        "401 body names the auth mode:\n{resp_body}"
    );

    // The printed per-process token authorizes.
    let token = serve_token(&serve);
    let (status, _, _) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(&body),
    );
    assert_eq!(status, 200, "printed token authorizes");

    // A wrong bearer is still a 401.
    let (status, _, _) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            "not-the-token",
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(&body),
    );
    assert_eq!(status, 401, "wrong bearer is unauthorized");
}

/// `/oauth/token` never returns a working credential: the stub advertises
/// discovery and refuses to issue.
#[test]
fn oauth_token_never_issues_a_credential() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());

    for grant in [
        "grant_type=authorization_code&code=dummy-auth-code",
        "grant_type=refresh_token&refresh_token=x",
        "grant_type=authorization_code&code=wrong",
    ] {
        let (status, _, body) = http_request(
            serve.port,
            "POST",
            "/oauth/token",
            &[(
                "Content-Type".to_string(),
                "application/x-www-form-urlencoded".to_string(),
            )],
            Some(grant),
        );
        assert!(
            status == 400 || status == 401 || status == 403,
            "/oauth/token refuses, got {status}:\n{body}"
        );
        assert!(
            !body.contains("access_token"),
            "/oauth/token issues no credential:\n{body}"
        );
    }

    // And the refused shape cannot be used as a bearer afterwards.
    let (status, _, _) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            "mcp-access-token-dummy",
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": { "_meta": stateless_meta() }
            })
            .to_string(),
        ),
    );
    assert_eq!(
        status, 401,
        "the old dummy token no longer authorizes anything"
    );
}

/// `/oauth/register` refuses instead of handing out a client credential.
#[test]
fn oauth_register_refuses_without_issuing() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());

    let (status, _, body) = http_request(
        serve.port,
        "POST",
        "/oauth/register",
        &[("Content-Type".to_string(), "application/json".to_string())],
        Some(&json!({"redirect_uris": ["http://localhost:9/cb"], "client_name": "t"}).to_string()),
    );
    assert!(
        status == 400 || status == 401 || status == 403,
        "/oauth/register refuses, got {status}:\n{body}"
    );
    assert!(
        !body.contains("client_id") || body.contains("error"),
        "/oauth/register issues no credential:\n{body}"
    );
}

/// The authorization server metadata self-describes the mode.
#[test]
fn authorization_server_metadata_names_the_mode() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());

    let (status, _, body) = http_request(
        serve.port,
        "GET",
        "/.well-known/oauth-authorization-server",
        &[],
        None,
    );
    assert_eq!(status, 200, "metadata is served");
    let meta: Value =
        serde_json::from_str(&body).unwrap_or_else(|_| panic!("metadata parses:\n{body}"));
    assert!(
        meta.get("codanna_auth_mode")
            .and_then(Value::as_str)
            .is_some(),
        "metadata names the auth mode: {meta}"
    );
}

/// The authorize page states plainly that no credential is issued and
/// reflects no unescaped caller input.
#[test]
fn authorize_page_issues_nothing_and_escapes_input() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());

    let (status, head, body) = http_request(
        serve.port,
        "GET",
        "/oauth/authorize?client_id=%3Cscript%3Ealert(1)%3C%2Fscript%3E&redirect_uri=https%3A%2F%2Fevil.example%2Fcb&state=%22quoted%22",
        &[],
        None,
    );
    assert!(
        status == 200 || status == 302,
        "authorize answers, got {status}"
    );
    assert!(
        !body.contains("<script>") && !body.contains("alert(1)"),
        "no unescaped caller input reflected:\n{body}"
    );
    assert!(
        !body.contains("access_token") && !body.contains("dummy-auth-code"),
        "no credential in the authorize response:\n{body}"
    );
    assert!(
        header_value(&head, "content-security-policy")
            .is_some_and(|v| v.contains("default-src 'none'")),
        "authorize carries a locked-down CSP\nhead:\n{head}"
    );
    assert!(
        header_value(&head, "x-content-type-options").is_some_and(|v| v == "nosniff"),
        "authorize carries nosniff\nhead:\n{head}"
    );
}

/// `Origin: https://evil.example` is rejected; a missing `Origin`
/// (non-browser clients) keeps working.
#[test]
fn evil_origin_rejected_missing_origin_allowed() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": { "_meta": stateless_meta() }
    })
    .to_string();
    let (status, _, _) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/list",
            &[
                ("MCP-Protocol-Version", "2026-07-28"),
                ("Origin", "https://evil.example"),
            ],
        ),
        Some(&body),
    );
    assert_eq!(
        status, 403,
        "cross-origin request is rejected, got {status}"
    );

    let (status, _, _) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(&body),
    );
    assert_eq!(status, 200, "origin-less client keeps working");

    // A forged Host is still rejected by the transport's own allowlist.
    // (Raw socket: the harness always emits the legitimate Host line, so
    // the forgery needs full control of the head.)
    {
        use std::io::Write;
        let mut stream = TcpStream::connect(("127.0.0.1", serve.port)).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(8)))
            .expect("read timeout");
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": { "_meta": stateless_meta() }
        })
        .to_string();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: evil.example\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nMcp-Method: tools/list\r\nMCP-Protocol-Version: 2026-07-28\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .expect("write forged request");
        let mut head = Vec::new();
        let mut buf = [0u8; 1024];
        let deadline = Instant::now() + Duration::from_secs(8);
        while Instant::now() < deadline {
            match stream.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    head.extend_from_slice(&buf[..n]);
                    if head.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
            }
        }
        let head = String::from_utf8_lossy(&head).to_string();
        let status: u16 = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        assert_ne!(status, 200, "forged Host is rejected, got {status}\n{head}");
    }
}

/// The startup banner names the auth mode unconditionally.
#[test]
fn startup_banner_names_the_auth_mode() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let stderr = serve_stderr(&serve);
    assert!(
        stderr.contains("Auth mode:"),
        "banner names the auth mode\nstderr:\n{stderr}"
    );
}

/// Malformed JSON bodies are 400 with a JSON-RPC parse error (-32700),
/// never 415 with a raw transport message.
#[test]
fn malformed_json_is_400_with_parse_error() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    let raw = "{not valid json!!!}";
    let (status, head, body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/list",
            &[("MCP-Protocol-Version", "2026-07-28")],
        ),
        Some(raw),
    );
    assert_eq!(
        status, 400,
        "malformed JSON is a client error\nhead:\n{head}\nbody:\n{body}"
    );
    let payload: Value =
        serde_json::from_str(&body).unwrap_or_else(|_| panic!("400 body is JSON-RPC\n{body}"));
    assert_eq!(
        payload["error"]["code"], -32700,
        "malformed JSON maps to parse error\n{payload}"
    );
}

/// A bad tool argument names the field but never leaks the schema: no
/// `expected one of` detail on any transport surface.
#[test]
fn tool_param_error_strips_schema_detail() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "search_symbols",
            "arguments": {"query": "x", "bogus": 1},
            "_meta": stateless_meta(),
        }
    })
    .to_string();
    let (status, _, resp_body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(
            &token,
            "tools/call",
            &[
                ("MCP-Protocol-Version", "2026-07-28"),
                ("Mcp-Name", "search_symbols"),
            ],
        ),
        Some(&body),
    );
    assert_eq!(
        status, 200,
        "tool argument errors are tool results, not transport errors"
    );
    let payload = response_payload(&resp_body);
    let text = payload["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("tool error carries text\n{payload}"));
    assert!(
        text.contains("failed to deserialize parameters"),
        "error names the failure\n{text}"
    );
    assert!(
        text.contains("bogus"),
        "error names the offending field\n{text}"
    );
    assert!(
        !text.contains("expected"),
        "schema detail is stripped, field name stays\n{text}"
    );
    assert!(
        payload["result"]["isError"] == true,
        "argument errors are isError\n{payload}"
    );
}

/// A malformed `initialize` (missing `protocolVersion`) is -32602, never
/// the transport's `Session ID is required`.
#[test]
fn malformed_initialize_is_invalid_params() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    let body = json!({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "initialize",
        "params": {
            "capabilities": {},
            "clientInfo": {"name": "t", "version": "0"}
        }
    })
    .to_string();
    let (status, _, resp_body) = http_request(
        serve.port,
        "POST",
        "/mcp",
        &mcp_headers(&token, "initialize", &[]),
        Some(&body),
    );
    assert_eq!(status, 400, "malformed initialize is a client error");
    // The body may be plain JSON-RPC or SSE-wrapped; find the payload.
    let payload = response_payload(&resp_body);
    assert_eq!(
        payload["error"]["code"], -32602,
        "malformed initialize maps to invalid params, not session-required\n{payload}"
    );
    assert!(
        !resp_body.contains("Session ID is required"),
        "no transport leak in the refusal\n{resp_body}"
    );
}

/// A body that cannot be read (invalid chunk framing) is 400, never 500.
#[test]
fn unreadable_body_is_400_not_500() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    // Invalid chunked framing: the chunk-size line is not hex, so the
    // body stream errors instead of yielding bytes.
    let raw = format!(
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nMcp-Method: tools/list\r\nMCP-Protocol-Version: 2026-07-28\r\nTransfer-Encoding: chunked\r\n\r\nZZZ\r\n{{\"jsonrpc\":\"2.0\",\"id\":1}}\r\n0\r\n\r\n",
        port = serve.port,
    );
    let mut stream = TcpStream::connect(("127.0.0.1", serve.port)).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(8)))
        .expect("read timeout");
    {
        use std::io::Write;
        stream
            .write_all(raw.as_bytes())
            .expect("write invalid framing");
    }
    let mut head = Vec::new();
    let mut buf = [0u8; 1024];
    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline {
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                head.extend_from_slice(&buf[..n]);
                if head.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
        }
    }
    let head = String::from_utf8_lossy(&head).to_string();
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    assert_eq!(
        status, 400,
        "unreadable bodies are client errors, never 500\n{head}"
    );
}

/// Control workload for the hardening calibration: 8 concurrent clients
/// × 4 sequential stateless calls plus 8 concurrent legacy sessions must
/// never hit the concurrency limit, the body limit, the timeout, or the
/// session cap. Any 429/408/413 here is a false rejection and a defect.
#[test]
fn control_workload_never_hits_a_bound() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);
    let port = serve.port;

    // Stateless leg: 8 threads × 4 `tools/list`.
    let failures = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    for client in 0..8u64 {
        let token = token.clone();
        let failures = std::sync::Arc::clone(&failures);
        handles.push(std::thread::spawn(move || {
            for call in 0..4u64 {
                let body = json!({
                    "jsonrpc": "2.0",
                    "id": client * 10 + call,
                    "method": "tools/list",
                    "params": { "_meta": stateless_meta() }
                })
                .to_string();
                let (status, head, resp_body) = http_request(
                    port,
                    "POST",
                    "/mcp",
                    &mcp_headers(
                        &token,
                        "tools/list",
                        &[("MCP-Protocol-Version", "2026-07-28")],
                    ),
                    Some(&body),
                );
                if status != 200 {
                    failures.lock().expect("failures lock").push(format!(
                        "stateless client {client} call {call}: status {status}\nhead:\n{head}\nbody:\n{resp_body}"
                    ));
                }
                assert!(
                    status != 429 && status != 408 && status != 413,
                    "control request falsely rejected with {status}\nhead:\n{head}"
                );
            }
        }));
    }
    for handle in handles {
        handle.join().expect("client thread joins");
    }

    // Legacy leg: 8 concurrent session handshakes, each followed by a
    // session-bound `tools/list`. All must succeed without hitting the cap.
    let mut handles = Vec::new();
    for client in 0..8u64 {
        let token = token.clone();
        let failures = std::sync::Arc::clone(&failures);
        handles.push(std::thread::spawn(move || {
            let init = json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "control-workload", "version": "0"}
                }
            })
            .to_string();
            let (status, head, body) = http_request(
                port,
                "POST",
                "/mcp",
                &mcp_headers(&token, "initialize", &[]),
                Some(&init),
            );
            if status != 200 {
                failures.lock().expect("failures lock").push(format!(
                    "legacy client {client} initialize: status {status}\nhead:\n{head}\nbody:\n{body}"
                ));
                return;
            }
            let sid = match header_value(&head, "mcp-session-id") {
                Some(sid) => sid.to_string(),
                None => {
                    failures.lock().expect("failures lock").push(format!(
                        "legacy client {client}: no session minted\nhead:\n{head}"
                    ));
                    return;
                }
            };
            let list = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).to_string();
            let (status, head, resp_body) = http_request(
                port,
                "POST",
                "/mcp",
                &mcp_headers(&token, "tools/list", &[("Mcp-Session-Id", &sid)]),
                Some(&list),
            );
            if status != 200 {
                failures.lock().expect("failures lock").push(format!(
                    "legacy client {client} tools/list on {sid}: status {status}\nhead:\n{head}\nbody:\n{resp_body}"
                ));
            }
            assert!(
                status != 429 && status != 408 && status != 413,
                "control session falsely rejected with {status}\nhead:\n{head}"
            );
        }));
    }
    for handle in handles {
        handle.join().expect("session thread joins");
    }

    let failures = failures.lock().expect("failures lock");
    assert!(
        failures.is_empty(),
        "control workload false rejections: {}\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
}

/// A truncated body (fewer bytes than `Content-Length` declares, then EOF)
/// is 400, never a hang and never 500.
#[test]
fn truncated_body_is_400_not_a_hang() {
    let workspace = seed_workspace();
    let serve = spawn_http_serve(workspace.path());
    let token = serve_token(&serve);

    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": { "_meta": stateless_meta() }
    })
    .to_string();
    // Declare more than is sent, then shut down the write half so the
    // server sees EOF mid-body instead of waiting forever.
    let declared = body.len() + 100;
    let mut stream = TcpStream::connect(("127.0.0.1", serve.port)).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(8)))
        .expect("read timeout");
    {
        use std::io::Write;
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nMcp-Method: tools/list\r\nMCP-Protocol-Version: 2026-07-28\r\nContent-Length: {declared}\r\n\r\n{body}",
            port = serve.port,
        )
        .expect("write truncated body");
        stream
            .shutdown(std::net::Shutdown::Write)
            .expect("shutdown write");
    }
    let mut head = Vec::new();
    let mut buf = [0u8; 1024];
    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline {
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                head.extend_from_slice(&buf[..n]);
                if head.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
        }
    }
    let head = String::from_utf8_lossy(&head).to_string();
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    assert_eq!(
        status, 400,
        "truncated bodies are client errors, never a hang or 500\n{head}"
    );
}

/// The harness fails loudly on a hung server: one SSE frame and then
/// silence must not parse as a passing response. A stub that emits a
/// single `data:` line without the chunk terminator and then stalls is
/// answered by the raw reader with a hard timeout failure, never a 200.
#[test]
fn hung_server_frame_without_terminator_is_a_hard_failure() {
    use std::io::Write;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("stub binds");
    let port = listener.local_addr().expect("stub addr").port();
    let stub = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("stub accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("stub read timeout");
        // Read the request head, then emit one SSE frame without the
        // closing `0` chunk and stall: the harness must not call this a
        // complete response.
        let mut buf = [0u8; 4096];
        let mut seen = Vec::new();
        while !seen.windows(4).any(|w| w == b"\r\n\r\n") {
            match stream.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => seen.extend_from_slice(&buf[..n]),
            }
        }
        let _ = stream.write_all(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n46\r\ndata: {\"jsonrpc\":\"2.0\",\"id\":1}\r\n",
        );
        // Stall past the reader's timeout instead of terminating.
        std::thread::sleep(Duration::from_secs(6));
    });

    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    {
        use std::io::Write;
        stream
            .write_all(b"POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n")
            .expect("write stub request");
    }
    // The terminator never arrives: the raw reader must fail hard.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        read_until_chunk_terminator(&mut stream)
    }));
    assert!(
        result.is_err(),
        "a frame without its terminator must be a hard failure, never a pass"
    );
    stub.join().expect("stub joins");
}

/// The harness fails loudly on framing anomalies: garbage that is not
/// chunk framing must never parse as a passing payload. A stub that
/// answers with an invalid chunk size is rejected by the response parser
/// instead of surfacing a phantom 200.
#[test]
fn framing_anomaly_never_parses_as_a_pass() {
    use std::io::Write;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("stub binds");
    let port = listener.local_addr().expect("stub addr").port();
    let stub = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("stub accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("stub read timeout");
        let mut buf = [0u8; 4096];
        let mut seen = Vec::new();
        while !seen.windows(4).any(|w| w == b"\r\n\r\n") {
            match stream.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => seen.extend_from_slice(&buf[..n]),
            }
        }
        // Not chunk framing at all: the terminator check must refuse it.
        let _ = stream.write_all(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\nthis is not chunked framing",
        );
        std::thread::sleep(Duration::from_millis(500));
    });

    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream
        .write_all(b"POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n")
        .expect("write stub request");
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        read_until_chunk_terminator(&mut stream)
    }));
    assert!(
        result.is_err(),
        "a framing anomaly must be a hard failure, never a pass"
    );
    stub.join().expect("stub joins");
}
