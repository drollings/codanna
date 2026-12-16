//! Exit-code contract matrix for `codanna mcp` (tool x outcome x mode).
//!
//! The envelope's declared `exit_code` and the delivered process exit must
//! agree on every JSON path; text mode follows the same 0/1/2 vocabulary
//! (success / not_found / error) for outcome-bearing tools.

use serde_json::Value;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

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

fn write_fixture(workspace: &Path) {
    let src = workspace.join("src");
    std::fs::create_dir_all(&src).expect("create src dir");
    std::fs::write(
        src.join("alpha.rs"),
        r#"
pub fn unique_target() -> i32 {
    41
}

pub fn unique_caller() -> i32 {
    unique_target() + 1
}

pub fn dup_name() -> i32 {
    1
}
"#,
    )
    .expect("write alpha fixture");
    std::fs::write(
        src.join("beta.rs"),
        r#"
pub fn dup_name() -> i32 {
    2
}
"#,
    )
    .expect("write beta fixture");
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

fn envelope_exit_code(stdout: &str) -> i64 {
    let payload: Value = serde_json::from_str(stdout)
        .unwrap_or_else(|e| panic!("stdout is not a JSON envelope: {e}\nstdout:\n{stdout}"));
    payload["exit_code"]
        .as_i64()
        .unwrap_or_else(|| panic!("envelope has no exit_code\nstdout:\n{stdout}"))
}

#[test]
fn mcp_exit_codes_match_envelope_across_tools_outcomes_and_modes() {
    let workspace = TempDir::new().expect("temp dir");
    write_fixture(workspace.path());
    write_settings(workspace.path());

    let (index_code, index_stdout, index_stderr) = run_cli(
        workspace.path(),
        &["index", "src", "--force", "--no-progress"],
    );
    assert_eq!(
        index_code, 0,
        "index should succeed\nstdout:\n{index_stdout}\nstderr:\n{index_stderr}"
    );

    // JSON mode: process exit must equal the envelope's declared exit_code.
    // (tool invocation, expected exit)
    let json_cases: &[(&[&str], i32)] = &[
        (&["mcp", "find_symbol", "name:unique_target", "--json"], 0),
        (&["mcp", "find_symbol", "name:zz_missing", "--json"], 1),
        (&["mcp", "get_calls", "name:zz_missing", "--json"], 1),
        (&["mcp", "find_callers", "name:zz_missing", "--json"], 1),
        (&["mcp", "analyze_impact", "name:zz_missing", "--json"], 1),
        (&["mcp", "search_symbols", "query:zzqqxx", "--json"], 1),
        (&["mcp", "get_calls", "name:dup_name", "--json"], 2),
        // `name:` is the canonical key — it resolves.
        (&["mcp", "get_calls", "name:unique_target", "--json"], 0),
        // `name:` is the canonical key on analyze_impact too — it resolves.
        (
            &["mcp", "analyze_impact", "name:unique_target", "--json"],
            0,
        ),
        // A name disagreeing with the id is contradictory input: fail closed.
        (
            &[
                "mcp",
                "get_calls",
                "name:zz_missing",
                "symbol_id:5",
                "--json",
            ],
            2,
        ),
        (
            &[
                "mcp",
                "find_symbol",
                "name:unique_target",
                "symbol_id:999",
                "--json",
            ],
            2,
        ),
        (
            &[
                "mcp",
                "analyze_impact",
                "name:unique_target",
                "bogus:1",
                "--json",
            ],
            2,
        ),
    ];

    for (args, expected) in json_cases {
        let (code, stdout, stderr) = run_cli(workspace.path(), args);
        assert_eq!(
            code, *expected,
            "process exit for {args:?}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        let declared = envelope_exit_code(&stdout);
        assert_eq!(
            declared, *expected as i64,
            "envelope exit_code must equal process exit for {args:?}\nstdout:\n{stdout}"
        );
    }

    // depth: is a documented alias of max_depth: on analyze_impact —
    // it must apply, never silently default.
    let (code, stdout, stderr) = run_cli(
        workspace.path(),
        &[
            "mcp",
            "analyze_impact",
            "name:unique_target",
            "depth:1",
            "--json",
        ],
    );
    assert_eq!(code, 0, "alias run should succeed\nstderr:\n{stderr}");
    let payload: Value = serde_json::from_str(&stdout).expect("parse alias envelope");
    assert_eq!(
        payload["meta"]["depth"].as_i64(),
        Some(1),
        "depth alias must apply, not default\nstdout:\n{stdout}"
    );

    // Text mode: same 0/1/2 vocabulary, no envelope to compare against.
    let text_cases: &[(&[&str], i32)] = &[
        (&["mcp", "find_symbol", "name:unique_target"], 0),
        (&["mcp", "find_symbol", "name:zz_missing"], 1),
        (&["mcp", "get_calls", "name:zz_missing"], 1),
        (&["mcp", "get_calls", "name:dup_name"], 2),
        (&["mcp", "get_calls", "name:unique_target"], 0),
        (&["mcp", "get_calls", "name:zz_missing", "symbol_id:5"], 2),
        (
            &["mcp", "find_symbol", "name:unique_target", "symbol_id:999"],
            2,
        ),
        (
            &["mcp", "analyze_impact", "name:unique_target", "bogus:1"],
            2,
        ),
    ];

    for (args, expected) in text_cases {
        let (code, stdout, stderr) = run_cli(workspace.path(), args);
        assert_eq!(
            code, *expected,
            "text-mode process exit for {args:?}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }

    // symbol_id: form — one resolution policy across renderings. The
    // ambiguity hint directs consumers to this form; the JSON collection
    // path must consume the handler's id-lookup arm.
    let (code, stdout, stderr) = run_cli(
        workspace.path(),
        &["mcp", "find_symbol", "name:unique_target", "--json"],
    );
    assert_eq!(code, 0, "id discovery should succeed\nstderr:\n{stderr}");
    let payload: Value = serde_json::from_str(&stdout).expect("parse find_symbol envelope");
    let id = payload["data"][0]["symbol"]["id"]
        .as_u64()
        .expect("symbol id in envelope data");
    let id_arg = format!("symbol_id:{id}");

    let (code, stdout, stderr) = run_cli(
        workspace.path(),
        &["mcp", "find_symbol", id_arg.as_str(), "--json"],
    );
    assert_eq!(
        code, 0,
        "json id form must resolve like text mode\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        envelope_exit_code(&stdout),
        0,
        "envelope exit_code for json id form\nstdout:\n{stdout}"
    );

    let (code, stdout, _) = run_cli(workspace.path(), &["mcp", "find_symbol", id_arg.as_str()]);
    assert_eq!(code, 0, "text id form should resolve\nstdout:\n{stdout}");
    assert!(
        stdout.contains("named 'unique_target'"),
        "id-form header names the resolved symbol, not the raw query\nstdout:\n{stdout}"
    );

    // An unreachable id is not_found in both modes; a non-numeric id is
    // malformed input (invalid args), not a miss.
    let (code, stdout, _) = run_cli(
        workspace.path(),
        &["mcp", "find_symbol", "symbol_id:4294967295", "--json"],
    );
    assert_eq!(
        code, 1,
        "json unreachable id exits not_found\nstdout:\n{stdout}"
    );
    assert_eq!(
        envelope_exit_code(&stdout),
        1,
        "envelope exit_code for unreachable id\nstdout:\n{stdout}"
    );
    let (code, stdout, _) = run_cli(
        workspace.path(),
        &["mcp", "find_symbol", "symbol_id:4294967295"],
    );
    assert_eq!(
        code, 1,
        "text unreachable id exits not_found\nstdout:\n{stdout}"
    );

    let (code, stdout, _) = run_cli(
        workspace.path(),
        &["mcp", "find_symbol", "symbol_id:abc", "--json"],
    );
    assert_eq!(
        code, 2,
        "json malformed id exits invalid\nstdout:\n{stdout}"
    );
    assert_eq!(
        envelope_exit_code(&stdout),
        2,
        "envelope exit_code for malformed id\nstdout:\n{stdout}"
    );
    let (code, stdout, _) = run_cli(workspace.path(), &["mcp", "find_symbol", "symbol_id:abc"]);
    assert_eq!(
        code, 2,
        "text malformed id exits invalid\nstdout:\n{stdout}"
    );
}

fn envelope_message(stdout: &str) -> String {
    let payload: Value = serde_json::from_str(stdout)
        .unwrap_or_else(|e| panic!("stdout is not a JSON envelope: {e}\nstdout:\n{stdout}"));
    payload["message"]
        .as_str()
        .unwrap_or_else(|| panic!("envelope has no message\nstdout:\n{stdout}"))
        .to_string()
}

/// Strict deserialization: a present-but-wrongly-typed argument is an
/// exit-2 error naming the field — never a silent default.
#[test]
fn one_shot_type_confused_arguments_exit_2_naming_the_field() {
    let workspace = TempDir::new().expect("temp dir");
    write_fixture(workspace.path());
    write_settings(workspace.path());

    let (index_code, index_stdout, index_stderr) = run_cli(
        workspace.path(),
        &["index", "src", "--force", "--no-progress"],
    );
    assert_eq!(
        index_code, 0,
        "index should succeed\nstdout:\n{index_stdout}\nstderr:\n{index_stderr}"
    );

    // (tool invocation, field the message must name)
    let cases: &[(&[&str], &str)] = &[
        (
            &["mcp", "search_symbols", "query:qq", "limit:abc", "--json"],
            "limit",
        ),
        (
            &["mcp", "search_symbols", "query:qq", "limit:-1", "--json"],
            "limit",
        ),
        (
            &[
                "mcp",
                "analyze_impact",
                "name:unique_target",
                "max_depth:\"2\"",
                "--json",
            ],
            "max_depth",
        ),
        (
            &[
                "mcp",
                "semantic_search_docs",
                "query:q",
                "threshold:high",
                "--json",
            ],
            "threshold",
        ),
    ];

    for (args, field) in cases {
        let (code, stdout, stderr) = run_cli(workspace.path(), args);
        assert_eq!(
            code, 2,
            "type-confused args exit 2 for {args:?}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert_eq!(
            envelope_exit_code(&stdout),
            2,
            "envelope exit_code for {args:?}\nstdout:\n{stdout}"
        );
        // The serde error names the expected type; the hint line names the
        // accepted set — together the rejection output names the field.
        assert!(
            stdout.contains(field),
            "rejection names the field '{field}' for {args:?}\nstdout:\n{stdout}"
        );
    }
}

/// Unknown keys are serde errors: the message carries the offending field
/// and the accepted set, exactly as the serve path reports them.
#[test]
fn one_shot_unknown_keys_report_serdes_accepted_set() {
    let workspace = TempDir::new().expect("temp dir");
    write_fixture(workspace.path());
    write_settings(workspace.path());

    let (index_code, index_stdout, index_stderr) = run_cli(
        workspace.path(),
        &["index", "src", "--force", "--no-progress"],
    );
    assert_eq!(
        index_code, 0,
        "index should succeed\nstdout:\n{index_stdout}\nstderr:\n{index_stderr}"
    );

    let (code, stdout, stderr) = run_cli(
        workspace.path(),
        &[
            "mcp",
            "get_calls",
            "name:unique_target",
            "bogus:1",
            "--json",
        ],
    );
    assert_eq!(
        code, 2,
        "unknown key exits 2\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let message = envelope_message(&stdout);
    assert!(
        message.contains("unknown field") && message.contains("bogus"),
        "rejection names the offending field as serde does\nstdout:\n{stdout}"
    );
    assert!(
        stdout.contains("name"),
        "rejection names the accepted set via the hint line\nstdout:\n{stdout}"
    );
}

/// `{"symbol_id": null}` / `{"name": null}` on find_symbol is a clean
/// exit-2 error, never a panic from an unwrapped required param.
#[test]
fn one_shot_null_name_is_clean_error_not_panic() {
    let workspace = TempDir::new().expect("temp dir");
    write_fixture(workspace.path());
    write_settings(workspace.path());

    let (index_code, index_stdout, index_stderr) = run_cli(
        workspace.path(),
        &["index", "src", "--force", "--no-progress"],
    );
    assert_eq!(
        index_code, 0,
        "index should succeed\nstdout:\n{index_stdout}\nstderr:\n{index_stderr}"
    );

    for args in [
        vec!["mcp", "find_symbol", "--args", "{\"name\": null}", "--json"],
        vec![
            "mcp",
            "find_symbol",
            "--args",
            "{\"symbol_id\": null}",
            "--json",
        ],
    ] {
        let (code, stdout, stderr) = run_cli(workspace.path(), &args);
        assert!(
            code == 2,
            "null id-slot exits 2, never panics (101), for {args:?}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert_eq!(
            envelope_exit_code(&stdout),
            2,
            "envelope exit_code for {args:?}\nstdout:\n{stdout}"
        );
        assert!(
            !stderr.contains("panicked"),
            "no panic for {args:?}\nstderr:\n{stderr}"
        );
    }
}

/// One-shot/serve parity: the same argument set through the one-shot and
/// through a real `tools/call` JSON-RPC session must produce matching
/// error text, so the two paths cannot diverge again.
#[test]
fn one_shot_parity_with_serve_wire_errors() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;
    use std::sync::mpsc::Receiver;
    use std::time::{Duration, Instant};

    fn spawn_serve(
        workspace: &Path,
    ) -> (
        std::process::Child,
        std::process::ChildStdin,
        Receiver<String>,
    ) {
        let bin = codanna_binary();
        let test_home = workspace.join(".home");
        std::fs::create_dir_all(&test_home).expect("create test home");
        let mut child = std::process::Command::new(&bin)
            .arg("serve")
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
                match line {
                    Ok(l) => {
                        if tx.send(l).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        (child, stdin, rx)
    }

    fn recv_json(rx: &Receiver<String>) -> Value {
        let line = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("server response before timeout");
        serde_json::from_str(&line).expect("valid JSON-RPC line")
    }

    fn tools_call(
        stdin: &mut std::process::ChildStdin,
        rx: &Receiver<String>,
        id: i64,
        name: &str,
        arguments: Value,
    ) -> Value {
        use serde_json::json;
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments}
            })
        )
        .expect("write tools/call");
        stdin.flush().expect("flush tools/call");
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let msg = recv_json(rx);
            if msg.get("id").and_then(Value::as_i64) == Some(id) {
                return msg;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for tools/call response {id}; last line:\n{msg}"
            );
        }
    }

    fn wire_error_text(resp: &Value) -> String {
        assert_eq!(
            resp["result"]["isError"], true,
            "wire argument errors are isError content\n{resp}"
        );
        resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("wire error carries text\n{resp}"))
            .to_string()
    }

    let workspace = TempDir::new().expect("temp dir");
    write_fixture(workspace.path());
    write_settings(workspace.path());
    let (index_code, index_stdout, index_stderr) = run_cli(
        workspace.path(),
        &["index", "src", "--force", "--no-progress"],
    );
    assert_eq!(
        index_code, 0,
        "index should succeed\nstdout:\n{index_stdout}\nstderr:\n{index_stderr}"
    );

    let (mut child, mut stdin, rx) = spawn_serve(workspace.path());
    {
        use serde_json::json;
        use std::io::Write;
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "parity-test", "version": "0"}
                }
            })
        )
        .expect("write initialize");
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        .expect("write initialized");
        stdin.flush().expect("flush handshake");
        let init = recv_json(&rx);
        assert_eq!(init["id"], 1, "initialize response id\n{init}");
    }

    // Same argument set through both surfaces; the error text must match.
    // Serde failures are one text block on both sides. A missing target
    // splits per surface shape — envelope `message` plus `hint` on the
    // one-shot, joined with a newline on the wire — so the assertion joins
    // the envelope parts before comparing.
    let cases: &[(&str, Vec<&str>, Value)] = &[
        (
            "find_symbol",
            vec!["mcp", "find_symbol", "name:x", "bogus:1", "--json"],
            serde_json::json!({"name": "x", "bogus": 1}),
        ),
        (
            "search_symbols",
            vec!["mcp", "search_symbols", "query:q", "limit:abc", "--json"],
            serde_json::json!({"query": "q", "limit": "abc"}),
        ),
        (
            "find_symbol",
            vec!["mcp", "find_symbol", "--args", "{\"name\": null}", "--json"],
            serde_json::json!({"name": null}),
        ),
        (
            "find_symbol",
            vec![
                "mcp",
                "find_symbol",
                "name:zz_missing",
                "symbol_id:5",
                "--json",
            ],
            serde_json::json!({"name": "zz_missing", "symbol_id": 5}),
        ),
        (
            "find_symbol",
            vec!["mcp", "find_symbol", "symbol_name:x", "--json"],
            serde_json::json!({"symbol_name": "x"}),
        ),
    ];

    for (i, (tool, one_shot_args, wire_args)) in cases.iter().enumerate() {
        let wire = tools_call(&mut stdin, &rx, 10 + i as i64, tool, wire_args.clone());
        let wire_text = wire_error_text(&wire);
        let (code, stdout, stderr) = run_cli(workspace.path(), one_shot_args);
        assert_eq!(
            code, 2,
            "one-shot exits 2 for {one_shot_args:?}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        let payload: Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("stdout is a JSON envelope: {e}\nstdout:\n{stdout}"));
        let message = payload["message"].as_str().unwrap_or("");
        let expected_wire = match payload.get("hint").and_then(Value::as_str) {
            Some(hint) if wire_text.contains('\n') => format!("{message}\n{hint}"),
            _ => message.to_string(),
        };
        assert_eq!(
            expected_wire, wire_text,
            "one-shot and wire error text match for {one_shot_args:?}\none-shot:\n{stdout}\nwire:\n{wire}"
        );
    }

    drop(stdin);
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().expect("poll child") {
            assert!(status.success(), "serve exits clean, got {status:?}");
            break;
        }
        if start.elapsed() > Duration::from_secs(10) {
            let _ = child.kill();
            panic!("serve did not exit within 10s after stdin EOF");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Extra positionals are an error on every tool except `explain`, which
/// joins its words like the CLI instead of answering only the first.
#[test]
fn one_shot_extra_positionals_rejected_except_explain_joins() {
    let workspace = TempDir::new().expect("temp dir");
    write_fixture(workspace.path());
    write_settings(workspace.path());

    let (index_code, index_stdout, index_stderr) = run_cli(
        workspace.path(),
        &["index", "src", "--force", "--no-progress"],
    );
    assert_eq!(
        index_code, 0,
        "index should succeed\nstdout:\n{index_stdout}\nstderr:\n{index_stderr}"
    );

    let (code, stdout, stderr) = run_cli(
        workspace.path(),
        &["mcp", "get_index_info", "extra", "--json"],
    );
    assert_eq!(
        code, 2,
        "extra positional on a fixed-arity tool exits 2\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("Ignoring extra positional"),
        "no warn-and-drop on the strict path\nstderr:\n{stderr}"
    );

    // Plan-only needs no vectors, and the plan echoes the joined question.
    let (single_code, single_stdout, _) = run_cli(
        workspace.path(),
        &["mcp", "explain", "foo bar", "plan:true", "--json"],
    );
    let (joined_code, joined_stdout, joined_stderr) = run_cli(
        workspace.path(),
        &["mcp", "explain", "foo", "bar", "plan:true", "--json"],
    );
    assert_eq!(
        joined_code, single_code,
        "split words behave like the quoted form\nsingle:\n{single_stdout}\njoined:\n{joined_stdout}"
    );
    assert_eq!(
        joined_stdout, single_stdout,
        "explain joins positional words\nsingle:\n{single_stdout}\njoined:\n{joined_stdout}"
    );
    assert!(
        joined_stdout.contains("foo bar"),
        "joined question reaches the plan\nstdout:\n{joined_stdout}"
    );
    assert!(
        !joined_stderr.contains("Ignoring extra positional"),
        "explain never warns on extra words\nstderr:\n{joined_stderr}"
    );
}

/// A bare number for a string field is an explicit error naming the field
/// with the quoted-form escape hatch; a bare number for a numeric field
/// still coerces and serves.
#[test]
fn one_shot_string_field_rejects_bare_number_with_quoted_hint() {
    let workspace = TempDir::new().expect("temp dir");
    write_fixture(workspace.path());
    write_settings(workspace.path());

    let (index_code, index_stdout, index_stderr) = run_cli(
        workspace.path(),
        &["index", "src", "--force", "--no-progress"],
    );
    assert_eq!(
        index_code, 0,
        "index should succeed\nstdout:\n{index_stdout}\nstderr:\n{index_stderr}"
    );

    let (code, stdout, stderr) = run_cli(
        workspace.path(),
        &["mcp", "find_symbol", "name:42", "--json"],
    );
    assert_eq!(
        code, 2,
        "bare number for a string field exits invalid\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("name"),
        "rejection names the string field\nstdout:\n{stdout}"
    );
    assert!(
        stdout.contains("name:\"42\"") || stdout.to_lowercase().contains("quot"),
        "rejection hints the quoted form\nstdout:\n{stdout}"
    );

    let (code, stdout, stderr) = run_cli(
        workspace.path(),
        &["mcp", "find_symbol", "name:\"42\"", "--json"],
    );
    assert!(
        code == 1,
        "quoted numeric string is a lookup, not malformed input\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let (code, stdout, stderr) = run_cli(
        workspace.path(),
        &[
            "mcp",
            "search_symbols",
            "query:unique_target",
            "limit:10",
            "--json",
        ],
    );
    assert_eq!(
        code, 0,
        "numeric field still coerces and serves\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        envelope_exit_code(&stdout),
        0,
        "envelope exit_code for coerced numeric\nstdout:\n{stdout}"
    );
}
