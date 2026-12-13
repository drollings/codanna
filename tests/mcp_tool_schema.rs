//! The wire path is actually exercised: the alias / conflict / id matrix
//! runs through real `tools/call` sessions, and the emitted
//! `tools/list` schemas are asserted here — `additionalProperties`,
//! `required`, the `symbol_id` union, the `format` enum — plus a
//! structural meta-validation so a malformed schema fails at test time
//! rather than in a client.

use serde_json::Value;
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

fn write_fixture(workspace: &Path) {
    let src = workspace.join("src");
    std::fs::create_dir_all(&src).expect("create src dir");
    std::fs::write(
        src.join("alpha.rs"),
        "pub fn schema_target() -> i32 {\n    1\n}\n",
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
    let src_path = format!("\"{}\"", src_abs.display());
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
    let bin = codanna_binary();
    let test_home = workspace.path().join(".home");
    std::fs::create_dir_all(&test_home).expect("create test home");
    let output = Command::new(&bin)
        .args(["index", "src", "--no-progress"])
        .current_dir(workspace.path())
        .env("HOME", &test_home)
        .output()
        .expect("run index");
    assert!(
        output.status.success(),
        "seed index should succeed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    workspace
}

fn spawn_serve(workspace: &Path) -> (Child, std::process::ChildStdin, Receiver<String>) {
    let bin = codanna_binary();
    let test_home = workspace.join(".home");
    std::fs::create_dir_all(&test_home).expect("create test home");
    let mut child = Command::new(&bin)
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

fn tools_list(stdin: &mut std::process::ChildStdin, rx: &Receiver<String>) -> Value {
    use serde_json::json;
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
                "clientInfo": {"name": "schema-test", "version": "0"}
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
    let init = recv_json(rx);
    assert_eq!(init["id"], 1, "initialize response id\n{init}");

    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    )
    .expect("write tools/list");
    stdin.flush().expect("flush tools/list");
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let msg = recv_json(rx);
        if msg.get("id").and_then(Value::as_i64) == Some(2) {
            return msg;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for tools/list; last line:\n{msg}"
        );
    }
}

fn fetch_schemas() -> Vec<(String, Value)> {
    let workspace = seed_workspace();
    let (mut child, mut stdin, rx) = spawn_serve(workspace.path());
    let list = tools_list(&mut stdin, &rx);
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
    list["result"]["tools"]
        .as_array()
        .expect("tools/list returns tools")
        .iter()
        .map(|t| {
            (
                t["name"].as_str().expect("tool has name").to_string(),
                t["inputSchema"].clone(),
            )
        })
        .collect()
}

fn schema_of(schemas: &[(String, Value)], tool: &str) -> Value {
    schemas
        .iter()
        .find(|(name, _)| name == tool)
        .unwrap_or_else(|| panic!("tool {tool} is served"))
        .1
        .clone()
}

/// Every emitted tool schema is a closed object: no silent extra keys on
/// the wire, so `deny_unknown_fields` and the schema cannot disagree.
#[test]
fn every_tool_schema_is_a_closed_object() {
    let schemas = fetch_schemas();
    let names: Vec<&str> = schemas.iter().map(|(n, _)| n.as_str()).collect();
    for expected in [
        "find_symbol",
        "get_calls",
        "find_callers",
        "analyze_impact",
        "get_index_info",
        "search_symbols",
        "semantic_search_docs",
        "semantic_search_with_context",
        "search_documents",
        "explain",
    ] {
        assert!(
            names.contains(&expected),
            "tool {expected} is served, got: {names:?}"
        );
    }
    for (name, schema) in &schemas {
        assert_eq!(
            schema["type"], "object",
            "{name} schema is an object: {schema}"
        );
        assert!(
            schema
                .get("properties")
                .and_then(Value::as_object)
                .is_some(),
            "{name} schema carries properties: {schema}"
        );
        assert_eq!(
            schema["additionalProperties"], false,
            "{name} schema forbids unknown keys: {schema}"
        );
    }
}

/// The `required` set of every tool: id slots are optional everywhere
/// (the at-least-one rule is a manual check, not a schema key), queries
/// and questions are required, everything else defaults.
#[test]
fn required_sets_match_the_deserialization_contract() {
    let schemas = fetch_schemas();
    let required = |tool: &str| -> Vec<String> {
        schema_of(&schemas, tool)["required"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect()
    };
    assert_eq!(required("find_symbol"), Vec::<String>::new());
    assert_eq!(required("get_calls"), Vec::<String>::new());
    assert_eq!(required("find_callers"), Vec::<String>::new());
    assert_eq!(required("analyze_impact"), Vec::<String>::new());
    assert_eq!(required("search_symbols"), vec!["query".to_string()]);
    assert_eq!(required("semantic_search_docs"), vec!["query".to_string()]);
    assert_eq!(
        required("semantic_search_with_context"),
        vec!["query".to_string()]
    );
    assert_eq!(required("search_documents"), vec!["query".to_string()]);
    assert_eq!(required("explain"), vec!["question".to_string()]);
    assert_eq!(required("get_index_info"), Vec::<String>::new());
}

/// `symbol_id` is typed to accept the forms the description promises: a
/// number or a numeric string (plus null for absent). A schema that only
/// allowed integers would lie to every string-spelling client. References
/// into the schema's `$defs` are followed before asserting.
#[test]
fn symbol_id_type_union_matches_its_description() {
    let schemas = fetch_schemas();
    fn resolve<'a>(root: &'a Value, slot: &'a Value) -> Vec<&'a Value> {
        let mut out = vec![slot];
        if let Some(options) = slot.get("anyOf").and_then(Value::as_array) {
            for option in options {
                if let Some(target) = option
                    .get("$ref")
                    .and_then(Value::as_str)
                    .and_then(|r| r.strip_prefix("#/$defs/"))
                    .and_then(|name| root.get("$defs").and_then(|d| d.get(name)))
                {
                    out.extend(resolve(root, target));
                } else {
                    out.push(option);
                }
            }
        }
        out
    }
    for tool in ["find_symbol", "get_calls", "find_callers", "analyze_impact"] {
        let schema = schema_of(&schemas, tool);
        let slot = &schema["properties"]["symbol_id"];
        assert!(
            !slot.is_null(),
            "{tool} schema carries a symbol_id slot: {schema}"
        );
        let text = serde_json::to_string(&resolve(&schema, slot)).expect("slot serializes");
        for accepted in ["integer", "string"] {
            assert!(
                text.contains(accepted),
                "{tool} symbol_id accepts {accepted}: {text}"
            );
        }
        assert!(
            text.contains("number") || text.contains("numeric"),
            "{tool} symbol_id documents the accepted spellings: {text}"
        );
    }
}

/// The `explain` rendering is a closed vocabulary on the wire.
#[test]
fn explain_format_enum_is_present() {
    let schemas = fetch_schemas();
    let schema = schema_of(&schemas, "explain");
    let format = &schema["properties"]["format"];
    assert!(
        !format.is_null(),
        "explain schema carries a format slot: {schema}"
    );
    let text = serde_json::to_string(format).expect("format serializes");
    for variant in ["markdown", "json"] {
        assert!(
            text.contains(variant),
            "explain format enumerates {variant}: {text}"
        );
    }
}

/// The accepted-keys hint names exactly the schema's top-level properties:
/// a request field added without updating the hint fails here before users
/// see a stale hint.
#[test]
fn accepted_hints_name_exactly_the_schema_properties() {
    let schemas = fetch_schemas();
    for (tool, schema) in &schemas {
        let mut props: Vec<String> = schema["properties"]
            .as_object()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        props.sort();
        let hint = codanna::mcp::service::accepted_params_line(tool);
        let mut hinted: Vec<String> = if hint == format!("{tool} accepts no key:value parameters") {
            Vec::new()
        } else {
            hint
                .strip_prefix(&format!("Accepted parameters for {tool}: "))
                .unwrap_or_else(|| panic!("{tool} hint shape: {hint}"))
                .split(", ")
                .map(str::to_string)
                .collect()
        };
        hinted.sort();
        assert_eq!(
            hinted, props,
            "{tool} hint names exactly the schema properties"
        );
    }
}

/// Structural meta-validation: every emitted schema must itself be a
/// well-formed JSON Schema object (right types in the right places), so a
/// malformed schema fails here rather than in a client.
#[test]
fn emitted_schemas_are_well_formed_json_schema() {
    let schemas = fetch_schemas();
    for (name, schema) in &schemas {
        let obj = schema
            .as_object()
            .unwrap_or_else(|| panic!("{name} schema is an object: {schema}"));
        for key in obj.keys() {
            assert!(
                [
                    "type",
                    "properties",
                    "required",
                    "additionalProperties",
                    "$schema",
                    "$defs",
                    "description",
                    "title",
                ]
                .contains(&key.as_str()),
                "{name} schema has no unexpected top-level key {key:?}: {schema}"
            );
        }
        if let Some(defs) = obj.get("$defs").and_then(Value::as_object) {
            for (def, def_schema) in defs {
                assert!(
                    def_schema.is_object(),
                    "{name} $defs.{def} is an object: {def_schema}"
                );
            }
        }
        let properties = obj
            .get("properties")
            .and_then(Value::as_object)
            .unwrap_or_else(|| panic!("{name} schema properties is an object"));
        for (prop, prop_schema) in properties {
            assert!(
                prop_schema.is_object(),
                "{name}.{prop} schema is an object: {prop_schema}"
            );
            assert!(
                prop_schema
                    .get("description")
                    .and_then(Value::as_str)
                    .is_some(),
                "{name}.{prop} is documented for clients: {prop_schema}"
            );
        }
        if let Some(required) = obj.get("required") {
            let required = required
                .as_array()
                .unwrap_or_else(|| panic!("{name} required is an array"));
            for key in required {
                let key = key.as_str().expect("required entries are strings");
                assert!(
                    properties.contains_key(key),
                    "{name} required key {key:?} exists in properties"
                );
            }
        }
    }
}
