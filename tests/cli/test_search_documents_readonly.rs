//! `search_documents` is a read tool: against an unchanged collection it
//! leaves every file under the index directory byte-identical, returns
//! stable results, and still converges after a source edit (change-signal
//! sync) or a watcher-lane reindex.
//!
//! Fixture note: the collections are indexed with semantic search disabled,
//! so chunks carry no vectors and results are lexical-only with an explicit
//! "embeddings unavailable" gap. The first search therefore asserts lexical
//! results plus the gap and byte-identical files; after an edit the
//! change-signal sync serves the new content.

use serde_json::{Value, json};
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant, SystemTime};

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

fn write_settings_with_sync(workspace: &Path, sync_on_read: bool) {
    let codanna_dir = workspace.join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create .codanna");
    let src_abs = workspace.join("src").canonicalize().expect("canonical src");
    let src_path = crate::common::toml_path_literal(&src_abs);
    let settings = format!(
        r#"
index_path = ".codanna/index"

[indexing]
indexed_paths = [{src_path}]

[documents]
enabled = true
sync_on_read = {sync_on_read}

[documents.collections.docs]
paths = ["docs"]
patterns = ["**/*.md"]

[semantic_search]
enabled = false
"#
    );
    std::fs::write(codanna_dir.join("settings.toml"), settings).expect("write settings");
}

fn seed_workspace() -> TempDir {
    seed_workspace_with_sync(false)
}

fn seed_workspace_with_sync(sync_on_read: bool) -> TempDir {
    let workspace = TempDir::new().expect("temp dir");
    let src = workspace.path().join("src");
    std::fs::create_dir_all(&src).expect("create src");
    std::fs::write(
        src.join("alpha.rs"),
        "pub fn doc_target() -> i32 {\n    1\n}\n",
    )
    .expect("write fixture");
    let docs = workspace.path().join("docs");
    std::fs::create_dir_all(&docs).expect("create docs");
    std::fs::write(
        docs.join("guide.md"),
        "# Harbor Guide\n\nThe harbor lighthouse guides ships at night.\n",
    )
    .expect("write doc");
    write_settings_with_sync(workspace.path(), sync_on_read);
    let (code, stdout, stderr) = run_cli(workspace.path(), &["index", "src", "--no-progress"]);
    assert_eq!(
        code, 0,
        "seed code index\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let (code, stdout, stderr) = run_cli(
        workspace.path(),
        &[
            "documents",
            "index",
            "--collection",
            "docs",
            "--no-progress",
        ],
    );
    assert_eq!(
        code, 0,
        "seed documents index\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    workspace
}

/// Every regular file under the index directory: path, size, mtime.
fn snapshot_index(workspace: &Path) -> Vec<(PathBuf, u64, SystemTime)> {
    let root = workspace.join(".codanna/index");
    let mut out = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).unwrap_or_else(|_| panic!("read {}", dir.display()));
        for entry in entries {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            let meta = entry.metadata().expect("metadata");
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                out.push((
                    path.strip_prefix(&root).expect("prefix").to_path_buf(),
                    meta.len(),
                    meta.modified().expect("mtime"),
                ));
            }
        }
    }
    out.sort();
    assert!(!out.is_empty(), "fixture precondition: index has files");
    out
}

struct ServeSession {
    child: Child,
    stdin: std::process::ChildStdin,
    rx: Receiver<String>,
    stderr_rx: Receiver<String>,
}

fn spawn_serve(workspace: &Path, watch: bool) -> ServeSession {
    let bin = codanna_binary();
    let test_home = workspace.join(".home");
    std::fs::create_dir_all(&test_home).expect("create test home");
    let mut args = vec!["serve"];
    if watch {
        args.push("--watch");
    }
    let mut child = Command::new(&bin)
        .args(&args)
        .current_dir(workspace)
        .env("HOME", &test_home)
        .env("RUST_LOG", "warn,codanna::watcher::unified=info")
        // Hermetic: the watcher tests never need vectors; without this a
        // startup with semantic search enabled blocks on an
        // embedding-model download that never completes offline.
        .env("CODANNA_SEMANTIC_SEARCH__ENABLED", "false")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve");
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
    let (etx, erx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines() {
            if let Ok(line) = line {
                eprintln!("{line}");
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
                "clientInfo": {"name": "docs-readonly-test", "version": "0"}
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
    // The lane broadcasts standard resource notifications that can
    // interleave with call responses on a legacy session; match our id.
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

#[test]
fn search_documents_off_leaves_changed_collection_byte_identical_with_stale_gap() {
    // Default policy: sync-on-read is off. A read tool never takes the
    // store write guard and never calls `index_collection`, even when the
    // collection changed; staleness is named as a gap instead.
    let workspace = seed_workspace();
    let mut session = spawn_serve(workspace.path(), false);
    legacy_handshake(&mut session);

    let before = snapshot_index(workspace.path());

    // Cross a whole-second mtime boundary: the change signal compares
    // second-granularity mtimes, so an edit within the seed's second is
    // invisible to it.
    std::thread::sleep(Duration::from_millis(1100));

    std::fs::write(
        workspace.path().join("docs/guide.md"),
        "# Harbor Guide\n\nThe harbor lighthouse guides ships at night.\n\nThe beacon flashes crimson at midnight.\n",
    )
    .expect("edit doc");
    let searched = tools_call(
        &mut session,
        2,
        "search_documents",
        json!({"query": "crimson beacon midnight", "limit": 5}),
    );
    let searched_text = tool_text(&searched);
    assert!(
        !searched_text.contains("flashes"),
        "sync-off serves the existing index, not the edit\n{searched_text}"
    );
    assert!(
        searched_text.contains("not synced"),
        "staleness is named as a gap\n{searched_text}"
    );
    assert_eq!(
        before,
        snapshot_index(workspace.path()),
        "sync-off search persists nothing on a changed collection"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn search_documents_leaves_unchanged_collection_byte_identical() {
    // Opt-in path (`sync_on_read = true`): today's exact sync behavior —
    // the change-signal gate syncs only moved collections under a scoped
    // write guard, and the watcher lane plus explicit index remain the
    // default sync homes.
    let workspace = seed_workspace_with_sync(true);
    let mut session = spawn_serve(workspace.path(), false);
    legacy_handshake(&mut session);

    // Snapshot after serve startup so startup writes (if any) predate it.
    let before = snapshot_index(workspace.path());

    // Chunks were indexed without embeddings, so results are lexical-only
    // with an explicit gap. The guarantee that matters here: the call
    // persists nothing.
    let first = tools_call(
        &mut session,
        2,
        "search_documents",
        json!({"query": "harbor lighthouse", "limit": 5}),
    );
    let first_text = tool_text(&first);
    assert!(
        first_text.contains("harbor") && first_text.contains("embeddings unavailable"),
        "vectorless chunks serve lexically with a named gap\n{first_text}"
    );

    // No sync-on-read: every index file keeps its size and mtime. The old
    // unconditional auto-sync committed and rewrote state.json here.
    let after = snapshot_index(workspace.path());
    assert_eq!(
        before, after,
        "search_documents against an unchanged collection writes nothing"
    );

    // A source edit converges through the change-signal sync: the new
    // content embeds and serves, proving the read path still heals without
    // the unconditional auto-sync. Sleeps past the mtime second boundary
    // first (see above).
    std::thread::sleep(Duration::from_millis(1100));
    std::fs::write(
        workspace.path().join("docs/guide.md"),
        "# Harbor Guide\n\nThe harbor lighthouse guides ships at night.\n\nThe beacon flashes crimson at midnight.\n",
    )
    .expect("edit doc");
    let edited = tools_call(
        &mut session,
        3,
        "search_documents",
        json!({"query": "crimson beacon midnight", "limit": 5}),
    );
    let edited_text = tool_text(&edited);
    assert!(
        edited_text.contains("crimson"),
        "change-signal sync serves the edit\n{edited_text}"
    );

    // Past the sync the index is quiescent again: repeat searches are stable
    // and write nothing further.
    let synced = snapshot_index(workspace.path());
    let repeat = tools_call(
        &mut session,
        4,
        "search_documents",
        json!({"query": "crimson beacon midnight", "limit": 5}),
    );
    assert_eq!(
        tool_text(&repeat),
        edited_text,
        "repeat search is stable without auto-sync"
    );
    assert_eq!(
        synced,
        snapshot_index(workspace.path()),
        "quiescent search writes nothing"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}

#[test]
fn search_documents_picks_up_watcher_lane_reindex() {
    let workspace = seed_workspace();
    let mut session = spawn_serve(workspace.path(), true);
    assert!(
        wait_for_stderr(
            &session.stderr_rx,
            "Unified watcher started",
            crate::common::WATCHER_READY_TIMEOUT
        ),
        "watcher did not become ready"
    );
    legacy_handshake(&mut session);

    // The watch on the docs dir may still be registering at session start
    // under parallel-suite load; a write before it lands emits no event.
    // Re-touching is safe in every interleaving (the dual-generation suite
    // uses the same retry shape for created files).
    let mut lane_fired = false;
    for _ in 0..3 {
        std::fs::write(
            workspace.path().join("docs/guide.md"),
            "# Harbor Guide\n\nThe harbor lighthouse guides ships at night.\n\nThe beacon flashes crimson at midnight.\n",
        )
        .expect("edit doc");
        if wait_for_stderr(&session.stderr_rx, "reindexed", Duration::from_secs(15)) {
            lane_fired = true;
            break;
        }
    }
    assert!(lane_fired, "watcher document lane did not reindex the edit");

    let after = tools_call(
        &mut session,
        2,
        "search_documents",
        json!({"query": "crimson beacon midnight", "limit": 5}),
    );
    assert!(
        tool_text(&after).contains("crimson"),
        "watcher-lane reindex serves the edit\n{after}"
    );

    drop(session.stdin);
    wait_with_timeout(&mut session.child, Duration::from_secs(10));
}
