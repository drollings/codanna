//! Serve `--watch` applies the settings stack: edits reload, deletions fall
//! back to defaults, removals drop symbols and metadata. The locality strip,
//! canonical matching, and the committed-baseline retry discipline are all
//! pinned end to end here.

use serde_json::{Value, json};
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc::Receiver};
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
    crate::common::toml_path_literal(path)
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

fn write_settings(workspace: &Path, roots: &[&str]) {
    let codanna_dir = workspace.join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create .codanna");
    let literals = roots
        .iter()
        .map(|root| {
            let abs = workspace
                .join(root)
                .canonicalize()
                .expect("root resolvable");
            toml_path_literal(&abs)
        })
        .collect::<Vec<_>>()
        .join(", ");
    let settings = format!(
        "index_path = \".codanna/index\"\n\n[indexing]\nindexed_paths = [{literals}]\n\n[semantic_search]\nenabled = false\n"
    );
    std::fs::write(codanna_dir.join("settings.toml"), settings).expect("write settings");
}

fn write_root(workspace: &Path, name: &str) {
    let root = workspace.join(name);
    std::fs::create_dir_all(&root).expect("create root");
    std::fs::write(
        root.join(format!("{name}_one.rs")),
        format!("pub fn {name}_one() -> i32 {{\n    1\n}}\n"),
    )
    .expect("write fixture");
}

fn seed_workspace(roots: &[&str]) -> TempDir {
    let workspace = TempDir::new().expect("temp dir");
    for root in roots {
        write_root(workspace.path(), root);
    }
    write_settings(workspace.path(), roots);
    let paths: Vec<&str> = roots.to_vec();
    let mut args = vec!["index"];
    args.extend(paths);
    args.push("--no-progress");
    let (code, stdout, stderr) = run_cli(workspace.path(), &args);
    assert_eq!(
        code, 0,
        "seed index should succeed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    workspace
}

fn index_meta_paths(workspace: &Path) -> Vec<String> {
    let raw = std::fs::read_to_string(workspace.join(".codanna/index/index.meta"))
        .expect("index.meta exists");
    let meta: Value = serde_json::from_str(&raw).expect("index.meta parses");
    meta["indexed_paths"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect()
}

struct ServeSession {
    child: Child,
    stdin: std::process::ChildStdin,
    rx: Receiver<String>,
    stderr_rx: Receiver<String>,
    stderr_log: Arc<Mutex<Vec<String>>>,
}

fn spawn_serve(workspace: &Path, extra_args: &[&str]) -> ServeSession {
    let bin = codanna_binary();
    let test_home = workspace.join(".home");
    std::fs::create_dir_all(&test_home).expect("create test home");
    let mut child = Command::new(&bin)
        .arg("serve")
        .args(extra_args)
        .arg("--watch")
        .current_dir(workspace)
        .env("HOME", &test_home)
        .env("RUST_LOG", "warn,codanna::watcher::unified=info")
        // Hermetic: the watcher tests never need vectors; without this a
        // config-less startup enables semantic search by default (Q1) and
        // blocks on an embedding-model download that never completes
        // offline.
        .env("CODANNA_SEMANTIC_SEARCH__ENABLED", "false")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve --watch");
    let stdin = child.stdin.take().expect("child stdin");
    let stdout = child.stdout.take().expect("child stdout");
    let stderr = child.stderr.take().expect("child stderr");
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
    let log = Arc::new(Mutex::new(Vec::new()));
    let log_writer = Arc::clone(&log);
    let (etx, erx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines() {
            if let Ok(line) = line {
                eprintln!("{line}");
                log_writer.lock().expect("log lock").push(line.clone());
                if etx.send(line).is_err() {
                    break;
                }
            } else {
                break;
            }
        }
    });
    ServeSession {
        child,
        stdin,
        rx,
        stderr_rx: erx,
        stderr_log: log,
    }
}

fn recv_json(rx: &Receiver<String>) -> Value {
    let line = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("server response before timeout");
    serde_json::from_str(&line).expect("valid JSON-RPC line")
}

fn wait_for_stderr(rx: &Receiver<String>, needle: &str, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return false;
        };
        match rx.recv_timeout(remaining) {
            Ok(line) if line.contains(needle) => return true,
            Ok(_) => {}
            Err(_) => return false,
        }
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
                "clientInfo": {"name": "watch-stack-test", "version": "0"}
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

fn tools_call(session: &mut ServeSession, id: i64, name: &str, arguments: Value) -> Value {
    writeln!(
        session.stdin,
        "{}",
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        })
    )
    .expect("write tools/call");
    session.stdin.flush().expect("flush tools/call");
    // Legacy sessions receive standard resource notifications that can
    // interleave with call responses; match our id.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let msg = recv_json(&session.rx);
        if msg.get("id").and_then(Value::as_i64) == Some(id) {
            return msg;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for tools/call response {id}; last line:\n{msg}"
        );
    }
}

fn tool_text(resp: &Value) -> String {
    assert!(
        resp.get("error").is_none(),
        "tool call must not error\n{resp}"
    );
    resp["result"]["content"]
        .as_array()
        .unwrap_or_else(|| panic!("tool result carries content\n{resp}"))
        .iter()
        .filter_map(|block| block.get("text")?.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_tool_error(resp: &Value) -> bool {
    resp.get("error").is_some()
        || resp["result"].get("isError").and_then(Value::as_bool) == Some(true)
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

fn list_dirs(workspace: &Path) -> (i32, String) {
    let (code, stdout, _) = run_cli(workspace, &["list-dirs"]);
    (code, stdout)
}

#[test]
fn user_layer_edit_keeps_effective_paths_project_edit_reloads() {
    let workspace = seed_workspace(&["alpha"]);
    // User layer carries a project-local root (stripped) plus portable prefs.
    let user_dir = workspace.path().join(".home/.config/codanna");
    std::fs::create_dir_all(&user_dir).expect("create user config dir");
    let bogus = workspace.path().join("bogus");
    std::fs::create_dir_all(&bogus).expect("create bogus dir");
    std::fs::write(
        user_dir.join("settings.toml"),
        format!(
            "index_path = \".codanna/other-index\"\n\n[indexing]\nindexed_paths = [{}]\n",
            toml_path_literal(&bogus.canonicalize().expect("canonical bogus"))
        ),
    )
    .expect("write user layer");

    let mut session = spawn_serve(workspace.path(), &[]);
    // The watcher's own line proves the initial watch set registered
    // (including re-derived layer parents) before the first edit lands;
    // the serve-level line is the announcement once registration is
    // confirmed. Order is load-bearing: stderr is consumed as it is read.
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "[watcher] started",
            Duration::from_secs(20)
        ),
        "watcher task did not start"
    );
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "Unified watcher started",
            crate::common::WATCHER_READY_TIMEOUT
        ),
        "watcher did not become ready"
    );
    legacy_handshake(&mut session);

    // Touch the user layer: the locality strip keeps effective roots fixed,
    // so no reload fires.
    std::fs::write(
        user_dir.join("settings.toml"),
        format!(
            "index_path = \".codanna/other-index\"\n\n[indexing]\nindexed_paths = [{}]\n\n# touch\n",
            toml_path_literal(&bogus.canonicalize().expect("canonical bogus"))
        ),
    )
    .expect("touch user layer");
    assert!(
        !wait_for_stderr(
            &session.stderr_rx,
            "index reloaded, refreshing",
            Duration::from_secs(6)
        ),
        "a stripped user-layer edit must not move effective roots"
    );
    let (code, stdout) = list_dirs(workspace.path());
    assert_eq!(code, 0, "list-dirs works");
    assert!(
        stdout.contains("alpha") && !stdout.contains("bogus"),
        "effective paths unchanged by the user edit:\n{stdout}"
    );

    // Edit the project layer to add a root: the stack reloads, the stripped
    // user root stays out.
    write_root(workspace.path(), "beta");
    write_settings(workspace.path(), &["alpha", "beta"]);
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "index reloaded, refreshing",
            Duration::from_secs(30)
        ),
        "project edit did not reload"
    );
    let (code, stdout) = list_dirs(workspace.path());
    assert_eq!(code, 0, "list-dirs works");
    assert!(
        stdout.contains("alpha") && stdout.contains("beta") && !stdout.contains("bogus"),
        "reload carries project roots, never stripped user roots:\n{stdout}"
    );
    let found = tools_call(&mut session, 2, "find_symbol", json!({"name": "beta_one"}));
    assert!(
        !is_tool_error(&found) && tool_text(&found).contains("beta_one"),
        "added root is indexed after reload\n{found}"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn delete_project_layer_reloads_to_defaults() {
    let workspace = seed_workspace(&["alpha"]);
    let mut session = spawn_serve(workspace.path(), &[]);
    // The watcher's own line proves the initial watch set registered
    // (including re-derived layer parents) before the first edit lands;
    // the serve-level line is the announcement once registration is
    // confirmed. Order is load-bearing: stderr is consumed as it is read.
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "[watcher] started",
            Duration::from_secs(20)
        ),
        "watcher task did not start"
    );
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "Unified watcher started",
            crate::common::WATCHER_READY_TIMEOUT
        ),
        "watcher did not become ready"
    );
    legacy_handshake(&mut session);
    let before = tools_call(&mut session, 2, "find_symbol", json!({"name": "alpha_one"}));
    assert!(!is_tool_error(&before), "fixture symbol resolves\n{before}");

    std::fs::remove_file(workspace.path().join(".codanna/settings.toml"))
        .expect("delete project layer");
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "index reloaded, refreshing",
            Duration::from_secs(30)
        ),
        "deleting the project layer did not reload"
    );

    let missing = tools_call(&mut session, 3, "find_symbol", json!({"name": "alpha_one"}));
    assert!(
        is_tool_error(&missing) || tool_text(&missing).to_lowercase().contains("not found"),
        "dropped root symbols are gone, not stale\n{missing}"
    );
    let meta = index_meta_paths(workspace.path());
    assert!(
        !meta.iter().any(|p| p.contains("alpha")),
        "index.meta drops the removed root: {meta:?}"
    );
    let live = tools_call(&mut session, 4, "get_index_info", json!({}));
    assert!(
        !is_tool_error(&live),
        "server survives the deletion\n{live}"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn create_layer_after_startup_is_watched() {
    let workspace = TempDir::new().expect("temp dir");
    write_root(workspace.path(), "alpha");
    // No .codanna at startup: the layer is created afterwards.
    let mut session = spawn_serve(workspace.path(), &[]);
    // The watcher's own line proves the initial watch set registered
    // (including re-derived layer parents) before the first edit lands;
    // the serve-level line is the announcement once registration is
    // confirmed. Order is load-bearing: stderr is consumed as it is read.
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "[watcher] started",
            Duration::from_secs(20)
        ),
        "watcher task did not start"
    );
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "Unified watcher started",
            crate::common::WATCHER_READY_TIMEOUT
        ),
        "watcher did not become ready"
    );
    legacy_handshake(&mut session);

    write_settings(workspace.path(), &["alpha"]);
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "index reloaded, refreshing",
            Duration::from_secs(40)
        ),
        "a layer created after startup was not picked up"
    );
    let found = tools_call(&mut session, 2, "find_symbol", json!({"name": "alpha_one"}));
    assert!(
        !is_tool_error(&found) && tool_text(&found).contains("alpha_one"),
        "created layer is indexed after reload\n{found}"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn relative_config_matches_events() {
    let workspace = seed_workspace(&["alpha"]);
    // Serve through a relative project-layer path: the startup line prints
    // it verbatim, but events arrive absolute and must still match.
    let mut session = spawn_serve(workspace.path(), &["--config", ".codanna/settings.toml"]);
    // The watcher's own line proves the initial watch set registered
    // (including re-derived layer parents) before the first edit lands;
    // the serve-level line is the announcement once registration is
    // confirmed. Order is load-bearing: stderr is consumed as it is read.
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "[watcher] started",
            Duration::from_secs(20)
        ),
        "watcher task did not start"
    );
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "Unified watcher started",
            crate::common::WATCHER_READY_TIMEOUT
        ),
        "watcher did not become ready"
    );
    legacy_handshake(&mut session);

    write_root(workspace.path(), "beta");
    write_settings(workspace.path(), &["alpha", "beta"]);
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "index reloaded, refreshing",
            Duration::from_secs(30)
        ),
        "relative --config events did not match"
    );
    let found = tools_call(&mut session, 2, "find_symbol", json!({"name": "beta_one"}));
    assert!(
        !is_tool_error(&found) && tool_text(&found).contains("beta_one"),
        "reload through a relative --config indexes\n{found}"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn symlinked_user_layer_edit_reloads() {
    let workspace = seed_workspace(&["alpha"]);
    // User layer is a symlink (dotfiles workflow); editing the target must
    // match through canonicalization.
    let user_dir = workspace.path().join(".home/.config/codanna");
    std::fs::create_dir_all(&user_dir).expect("create user config dir");
    let target = workspace.path().join("real-user-settings.toml");
    std::fs::write(&target, "[logging]\ndefault = \"info\"\n").expect("write target");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&target, user_dir.join("settings.toml")).expect("symlink layer");

    let mut session = spawn_serve(workspace.path(), &[]);
    // The watcher's own line proves the initial watch set registered
    // (including re-derived layer parents) before the first edit lands;
    // the serve-level line is the announcement once registration is
    // confirmed. Order is load-bearing: stderr is consumed as it is read.
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "[watcher] started",
            Duration::from_secs(20)
        ),
        "watcher task did not start"
    );
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "Unified watcher started",
            crate::common::WATCHER_READY_TIMEOUT
        ),
        "watcher did not become ready"
    );
    legacy_handshake(&mut session);

    std::fs::write(&target, "[logging]\ndefault = \"info\"\n\n# touch\n").expect("edit target");
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "[config] modified",
            Duration::from_secs(20)
        ),
        "editing the symlink target did not match the user layer"
    );
    // Effective roots unchanged (user layer carries none), server healthy.
    let (code, stdout) = list_dirs(workspace.path());
    assert_eq!(code, 0, "server healthy");
    assert!(
        stdout.contains("alpha"),
        "effective roots intact:\n{stdout}"
    );
    let live = tools_call(&mut session, 2, "get_index_info", json!({}));
    assert!(!is_tool_error(&live), "server survives\n{live}");

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn invalid_layer_rejected_server_survives() {
    let workspace = seed_workspace(&["alpha"]);
    let mut session = spawn_serve(workspace.path(), &[]);
    // The watcher's own line proves the initial watch set registered
    // (including re-derived layer parents) before the first edit lands;
    // the serve-level line is the announcement once registration is
    // confirmed. Order is load-bearing: stderr is consumed as it is read.
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "[watcher] started",
            Duration::from_secs(20)
        ),
        "watcher task did not start"
    );
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "Unified watcher started",
            crate::common::WATCHER_READY_TIMEOUT
        ),
        "watcher did not become ready"
    );
    legacy_handshake(&mut session);

    // Unparsable TOML: rejected, previous config retained, server survives.
    std::fs::write(
        workspace.path().join(".codanna/settings.toml"),
        "indexing = [\nbroken toml = = =\n",
    )
    .expect("break settings");
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "config reload failed",
            Duration::from_secs(20)
        ),
        "invalid layer was not rejected"
    );
    let live = tools_call(&mut session, 2, "find_symbol", json!({"name": "alpha_one"}));
    assert!(
        !is_tool_error(&live) && tool_text(&live).contains("alpha_one"),
        "previous config retained\n{live}"
    );

    // Invalid value (fails validate): same fail-closed shape. The key must
    // land in the [indexing] table the helper emits, not as a trailing
    // bare key (which would address the last table instead).
    write_settings(workspace.path(), &["alpha"]);
    let text = std::fs::read_to_string(workspace.path().join(".codanna/settings.toml"))
        .expect("read settings");
    let text = text.replace(
        "indexed_paths = [",
        "tantivy_heap_mb = 5\nindexed_paths = [",
    );
    assert!(
        text.contains("tantivy_heap_mb = 5"),
        "fixture places the invalid key"
    );
    std::fs::write(workspace.path().join(".codanna/settings.toml"), text).expect("write");
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "reloaded config invalid",
            Duration::from_secs(20)
        ),
        "invalid value was not rejected"
    );
    let log = session.stderr_log.lock().expect("log lock").join("\n");
    assert!(
        log.contains("indexing.tantivy_heap_mb"),
        "rejection names the setting:\n{log}"
    );
    let live = tools_call(&mut session, 3, "find_symbol", json!({"name": "alpha_one"}));
    assert!(
        !is_tool_error(&live),
        "server survives invalid values\n{live}"
    );

    // Recovery: a valid edit reloads again.
    write_root(workspace.path(), "beta");
    write_settings(workspace.path(), &["alpha", "beta"]);
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "index reloaded, refreshing",
            Duration::from_secs(30)
        ),
        "no recovery after fixing the layer"
    );
    let found = tools_call(&mut session, 4, "find_symbol", json!({"name": "beta_one"}));
    assert!(
        !is_tool_error(&found) && tool_text(&found).contains("beta_one"),
        "recovery indexes\n{found}"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn removing_root_drops_symbols_and_meta() {
    let workspace = seed_workspace(&["alpha", "beta"]);
    let mut session = spawn_serve(workspace.path(), &[]);
    // The watcher's own line proves the initial watch set registered
    // (including re-derived layer parents) before the first edit lands;
    // the serve-level line is the announcement once registration is
    // confirmed. Order is load-bearing: stderr is consumed as it is read.
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "[watcher] started",
            Duration::from_secs(20)
        ),
        "watcher task did not start"
    );
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "Unified watcher started",
            crate::common::WATCHER_READY_TIMEOUT
        ),
        "watcher did not become ready"
    );
    legacy_handshake(&mut session);

    // Control: edits under a kept root reindex promptly (watcher is alive).
    let alpha_file = workspace.path().join("alpha/alpha_one.rs");
    let mut content = std::fs::read_to_string(&alpha_file).expect("read alpha");
    content.push_str("\npub fn alpha_two() -> i32 {\n    2\n}\n");
    std::fs::write(&alpha_file, content).expect("edit alpha");
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "[code] modified",
            Duration::from_secs(20)
        ),
        "control edit under kept root not observed"
    );

    // Drop beta from the project layer: symbols go, meta follows, and the
    // watch set shrinks (no reindex on later edits under beta).
    write_settings(workspace.path(), &["alpha"]);
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "index reloaded, refreshing",
            Duration::from_secs(30)
        ),
        "removing the root did not reload"
    );
    let missing = tools_call(&mut session, 2, "find_symbol", json!({"name": "beta_one"}));
    assert!(
        is_tool_error(&missing) || tool_text(&missing).to_lowercase().contains("not found"),
        "dropped root symbols are gone\n{missing}"
    );
    let meta = index_meta_paths(workspace.path());
    assert!(
        meta.iter().any(|p| p.contains("alpha")) && !meta.iter().any(|p| p.contains("beta")),
        "index.meta drops beta and keeps alpha: {meta:?}"
    );

    std::fs::write(
        workspace.path().join("beta/beta_one.rs"),
        "pub fn beta_one() -> i32 {\n    1\n}\n\n// touch\n",
    )
    .expect("edit dropped root");
    assert!(
        !wait_for_stderr(
            &session.stderr_rx,
            "[code] modified",
            Duration::from_secs(6)
        ),
        "edits under a dropped root must not reindex (watch set shrunk)"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn removing_missing_root_still_removed() {
    let workspace = seed_workspace(&["alpha", "beta"]);
    let mut session = spawn_serve(workspace.path(), &[]);
    // The watcher's own line proves the initial watch set registered
    // (including re-derived layer parents) before the first edit lands;
    // the serve-level line is the announcement once registration is
    // confirmed. Order is load-bearing: stderr is consumed as it is read.
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "[watcher] started",
            Duration::from_secs(20)
        ),
        "watcher task did not start"
    );
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "Unified watcher started",
            crate::common::WATCHER_READY_TIMEOUT
        ),
        "watcher did not become ready"
    );
    legacy_handshake(&mut session);

    // The `remove-dir` + `rm -rf` workflow: the directory is gone before the
    // layer drops it, so canonicalization fails and the lexical fallback
    // must carry the removal instead of warning it away.
    std::fs::remove_dir_all(workspace.path().join("beta")).expect("rm beta");
    write_settings(workspace.path(), &["alpha"]);
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "index reloaded, refreshing",
            Duration::from_secs(30)
        ),
        "removing a missing root did not reload"
    );
    let missing = tools_call(&mut session, 2, "find_symbol", json!({"name": "beta_one"}));
    assert!(
        is_tool_error(&missing) || tool_text(&missing).to_lowercase().contains("not found"),
        "missing root symbols are gone\n{missing}"
    );
    let meta = index_meta_paths(workspace.path());
    assert!(
        !meta.iter().any(|p| p.contains("beta")),
        "index.meta drops the missing root: {meta:?}"
    );
    let log = session.stderr_log.lock().expect("log lock").join("\n");
    assert!(
        !log.contains("settings merge"),
        "the lexical fallback must not downgrade the removal to a warning"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}
