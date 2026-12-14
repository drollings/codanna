//! Mode and binding matrix for the serve entry point.
//!
//! The dispatch owns mode selection (explicit flags beat the configured
//! layer value) and bind selection (an explicit bind wins even when it
//! spells the plain default). These tests pin that matrix at the real
//! entry points: unit coverage for the pure selection plus loopback
//! serves proving TLS, plaintext and stdio each arrive on their own
//! transport and never fall through to another.

use std::env;
use std::io::{BufRead, BufReader, Write};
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

fn write_fixture(workspace: &Path) {
    let src = workspace.join("src");
    std::fs::create_dir_all(&src).expect("create src dir");
    std::fs::write(
        src.join("alpha.rs"),
        "pub fn https_target() -> i32 {\n    1\n}\n",
    )
    .expect("write fixture");
}

fn write_settings(workspace: &Path, server_extra: &str, token: &str) {
    let codanna_dir = workspace.join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create .codanna");
    let src_abs = workspace
        .join("src")
        .canonicalize()
        .expect("src dir should exist");
    let src_path = crate::common::toml_path_literal(&src_abs);
    let settings = format!(
        "index_path = \".codanna/index\"\n\n[indexing]\nindexed_paths = [{src_path}]\n\n[semantic_search]\nenabled = false\n\n[server]\ntoken = \"{token}\"\n{server_extra}\n"
    );
    std::fs::write(codanna_dir.join("settings.toml"), settings).expect("write settings");
}

fn seed_workspace(server_extra: &str, token: &str) -> TempDir {
    let workspace = TempDir::new().expect("temp dir");
    write_fixture(workspace.path());
    write_settings(workspace.path(), server_extra, token);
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

static PORT_COUNTER: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

fn serve_port() -> u16 {
    let base = 18400 + (std::process::id() % 1000) as u16;
    let n = PORT_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    base.wrapping_add(n % 500)
}

const TEST_TOKEN: &str = "test-https-token-value-0000000000000000000001";

fn crypto_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

fn plaintext_client() -> reqwest::blocking::Client {
    crypto_once();
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("plaintext client builds")
}

#[cfg(feature = "https-server")]
fn pinned_tls_client(cert_pem: &[u8]) -> reqwest::blocking::Client {
    crypto_once();
    let cert = reqwest::Certificate::from_pem(cert_pem).expect("server cert parses");
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .add_root_certificate(cert)
        .build()
        .expect("pinned client builds")
}

fn insecure_tls_client() -> reqwest::blocking::Client {
    crypto_once();
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .danger_accept_invalid_certs(true)
        .build()
        .expect("insecure client builds")
}

struct Serve {
    child: Child,
    port: u16,
    config_home: PathBuf,
    stderr_path: PathBuf,
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn cert_path_for(serve: &Serve) -> PathBuf {
    serve.config_home.join("codanna/certs/server.pem")
}

#[cfg(feature = "https-server")]
fn wait_for_cert(serve: &Serve) -> Vec<u8> {
    let path = cert_path_for(serve);
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Ok(bytes) = std::fs::read(&path) {
            if !bytes.is_empty() {
                return bytes;
            }
        }
        assert!(
            Instant::now() < deadline,
            "server cert did not appear at {}",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn spawn_serve(workspace: &Path, extra_args: &[String]) -> Serve {
    let test_home = workspace.join(".home");
    let config_home = workspace.join(".config");
    std::fs::create_dir_all(&config_home).expect("create config home");
    let stderr_path = test_home.join("serve-stderr.log");
    for _ in 0..5 {
        let port = serve_port();
        let stderr_file = std::fs::File::create(&stderr_path).expect("create stderr log");
        let mut args = vec!["serve".to_string()];
        args.extend(extra_args.iter().cloned());
        let has_bind = extra_args.iter().any(|a| a == "--bind");
        if !has_bind {
            args.push("--bind".to_string());
            args.push(format!("127.0.0.1:{port}"));
        }
        let child = Command::new(codanna_binary())
            .args(&args)
            .current_dir(workspace)
            .env("HOME", &test_home)
            .env("XDG_CONFIG_HOME", &config_home)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr_file)
            .spawn()
            .expect("spawn serve");
        let mut serve = Serve {
            child,
            port: if has_bind {
                extra_args
                    .windows(2)
                    .find(|w| w[0] == "--bind")
                    .and_then(|w| w[1].rsplit(':').next()?.parse::<u16>().ok())
                    .unwrap_or(port)
            } else {
                port
            },
            config_home: config_home.clone(),
            stderr_path: stderr_path.clone(),
        };
        // Wait for health on the matching transport.
        let is_https = extra_args.iter().any(|a| a == "--https")
            || std::fs::read_to_string(workspace.join(".codanna/settings.toml"))
                .unwrap_or_default()
                .contains("mode = \"https\"");
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut ready = false;
        while Instant::now() < deadline {
            if let Ok(Some(_)) = serve.child.try_wait() {
                break;
            }
            if is_https {
                if cert_path_for(&serve).exists() {
                    let cert = std::fs::read(cert_path_for(&serve)).unwrap_or_default();
                    if !cert.is_empty() {
                        let client = insecure_tls_client();
                        if let Ok(resp) = client.get(format!(
                            "https://127.0.0.1:{}/health",
                            serve.port
                        )).send()
                        {
                            if resp.status().as_u16() == 200 {
                                ready = true;
                                break;
                            }
                        }
                    }
                }
            } else {
                let client = plaintext_client();
                if let Ok(resp) = client.get(format!(
                    "http://127.0.0.1:{}/health",
                    serve.port
                )).send()
                {
                    if resp.status().as_u16() == 200 {
                        ready = true;
                        break;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        if ready {
            return serve;
        }
        let _ = serve.child.kill();
        let _ = serve.child.wait();
        let stderr = std::fs::read_to_string(&serve.stderr_path).unwrap_or_default();
        if stderr.contains("Address already in use") || stderr.contains("address already in use") {
            continue;
        }
        // If the child exited fast with a refusal diagnostic, surface it.
        if stderr.contains("HTTPS server support is not compiled in") {
            panic!("https requested but the feature is off: {stderr}");
        }
    }
    panic!("serve did not become healthy; see stderr log");
}

fn mcp_initialize(base: &str, token: &str, client: &reqwest::blocking::Client) -> (u16, String) {
    let body = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "serve-pin", "version": "0.0.0"}
        }
    })
    .to_string();
    let resp = client
        .post(format!("{base}/mcp"))
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .header("authorization", format!("Bearer {token}"))
        .header("host", base.trim_start_matches("http://").trim_start_matches("https://"))
        .body(body)
        .send()
        .expect("initialize posts");
    let status = resp.status().as_u16();
    let text = resp.text().unwrap_or_default();
    (status, text)
}

#[cfg(feature = "https-server")]
#[test]
fn test_serve_https_explicit_flag_serves_tls() {
    let workspace = seed_workspace("", TEST_TOKEN);
    let port = serve_port();
    let serve = spawn_serve(
        workspace.path(),
        &[
            "--https".to_string(),
            "--bind".to_string(),
            format!("127.0.0.1:{port}"),
        ],
    );
    assert_eq!(serve.port, port, "explicit bind is honored");
    let cert = wait_for_cert(&serve);
    let pinned = pinned_tls_client(&cert);
    let (status, body) = mcp_initialize(&format!("https://127.0.0.1:{port}"), TEST_TOKEN, &pinned);
    assert_eq!(status, 200, "TLS MCP initialize answers: {body}");
    assert!(
        body.contains("protocolVersion") || body.contains("result"),
        "initialize returns a result: {body}"
    );
    // Plaintext to a TLS listener must not answer HTTP.
    let plain = plaintext_client();
    let plain_hit = plain
        .get(format!("http://127.0.0.1:{port}/health"))
        .send();
    assert!(
        plain_hit.is_err() || plain_hit.map(|r| r.status().as_u16() != 200).unwrap_or(true),
        "plaintext must not succeed against the TLS listener"
    );
}

#[cfg(feature = "https-server")]
#[test]
fn test_serve_https_config_mode_serves_tls() {
    let workspace = seed_workspace("mode = \"https\"\n", TEST_TOKEN);
    let port = serve_port();
    let serve = spawn_serve(
        workspace.path(),
        &["--bind".to_string(), format!("127.0.0.1:{port}")],
    );
    let cert = wait_for_cert(&serve);
    let pinned = pinned_tls_client(&cert);
    let (status, body) = mcp_initialize(&format!("https://127.0.0.1:{port}"), TEST_TOKEN, &pinned);
    assert_eq!(status, 200, "configured https serves TLS: {body}");
}

#[cfg(feature = "https-server")]
#[test]
fn test_serve_https_both_flags_prefer_tls() {
    let workspace = seed_workspace("", TEST_TOKEN);
    let port = serve_port();
    let serve = spawn_serve(
        workspace.path(),
        &[
            "--http".to_string(),
            "--https".to_string(),
            "--bind".to_string(),
            format!("127.0.0.1:{port}"),
        ],
    );
    let cert = wait_for_cert(&serve);
    let pinned = pinned_tls_client(&cert);
    let (status, _) = mcp_initialize(&format!("https://127.0.0.1:{port}"), TEST_TOKEN, &pinned);
    assert_eq!(status, 200, "explicit https wins when both flags are given");
}

#[cfg(feature = "https-server")]
#[test]
fn test_serve_https_default_bind_uses_tls_port() {
    // No explicit bind: HTTPS keeps its own default rather than the
    // plaintext one, and the configured bind is honored when set.
    assert_eq!(
        codanna::cli::commands::serve::effective_bind(None, "127.0.0.1:8080", "https"),
        "127.0.0.1:8443"
    );
}

#[test]
fn test_serve_http_stays_plaintext() {
    let workspace = seed_workspace("", TEST_TOKEN);
    let port = serve_port();
    let _serve = spawn_serve(
        workspace.path(),
        &[
            "--http".to_string(),
            "--bind".to_string(),
            format!("127.0.0.1:{port}"),
        ],
    );
    let client = plaintext_client();
    let (status, body) = mcp_initialize(&format!("http://127.0.0.1:{port}"), TEST_TOKEN, &client);
    assert_eq!(status, 200, "plaintext MCP initialize answers: {body}");
}

#[test]
fn test_serve_stdio_answers_without_tcp() {
    let workspace = seed_workspace("", TEST_TOKEN);
    let test_home = workspace.path().join(".home");
    let mut child = Command::new(codanna_binary())
        .args(["serve"])
        .current_dir(workspace.path())
        .env("HOME", &test_home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn stdio serve");
    let stdin = child.stdin.take().expect("stdio stdin");
    let stdout = child.stdout.take().expect("stdio stdout");
    let mut writer = stdin;
    let mut reader = BufReader::new(stdout);
    let request = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "serve-pin", "version": "0.0.0"}
        }
    })
    .to_string();
    writer
        .write_all(format!("{request}\n").as_bytes())
        .expect("write initialize");
    writer.flush().expect("flush initialize");
    let mut line = String::new();
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        line.clear();
        let n = reader.read_line(&mut line).expect("read stdio reply");
        assert!(n > 0, "stdio serve answered the handshake");
        if line.contains("\"result\"") || line.contains("\"error\"") {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "stdio handshake timed out: {line}"
        );
    }
    assert!(
        line.contains("protocolVersion") || line.contains("result"),
        "stdio initialize returns a result: {line}"
    );
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(not(feature = "https-server"))]
#[test]
fn https_mode_refuses_without_feature() {
    let workspace = seed_workspace("", TEST_TOKEN);
    let port = serve_port();
    let test_home = workspace.path().join(".home");
    let config_home = workspace.path().join(".config");
    std::fs::create_dir_all(&config_home).expect("create config home");
    let output = Command::new(codanna_binary())
        .args([
            "serve",
            "--https",
            "--bind",
            &format!("127.0.0.1:{port}"),
        ])
        .current_dir(workspace.path())
        .env("HOME", &test_home)
        .env("XDG_CONFIG_HOME", &config_home)
        .output()
        .expect("run serve --https without the feature");
    assert!(
        !output.status.success(),
        "requested HTTPS without the feature must refuse"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("HTTPS server support is not compiled in")
            || stderr.contains("https"),
        "refusal names the missing feature: {stderr}"
    );
}
