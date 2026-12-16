//! Text/JSON row-set parity across the serving surfaces.
//!
//! Both renders project the same gated row sets in the same order;
//! citations ride along on both, and the orientation card answers on
//! both while the off-switch restores legacy bytes on both.

use serde_json::Value;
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
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::current_dir().expect("current dir"));
    manifest_dir.join("target/debug/codanna")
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

fn setup(workspace: &Path) {
    let src = workspace.join("src");
    std::fs::create_dir_all(&src).expect("create src dir");
    std::fs::write(
        src.join("fixture.rs"),
        "/// Adds two numbers.\npub fn parity_target(a: i32) -> i32 {\n    a + 1\n}\n\npub fn parity_caller() -> i32 {\n    parity_target(1)\n}\n",
    )
    .expect("write fixture");
    let codanna_dir = workspace.join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create .codanna");
    let src_abs = src.canonicalize().expect("resolvable src");
    let settings = format!(
        r#"
index_path = ".codanna/index"

[indexing]
indexed_paths = [{}]

[semantic_search]
enabled = false
"#,
        crate::common::toml_path_literal(&src_abs)
    );
    std::fs::write(codanna_dir.join("settings.toml"), settings).expect("write settings");
    let (code, stdout, stderr) = run_cli(workspace, &["index", "src", "--force", "--no-progress"]);
    assert_eq!(
        code, 0,
        "index should succeed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

fn text_rows(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .filter_map(|line| {
            let line =
                line.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ');
            if line.starts_with("parity_") {
                line.split_whitespace().next().map(str::to_string)
            } else {
                None
            }
        })
        .collect()
}

fn json_rows(stdout: &str) -> Vec<(String, Option<Value>, Option<Value>)> {
    let payload: Value = serde_json::from_str(stdout)
        .unwrap_or_else(|e| panic!("stdout is not JSON: {e}\nstdout:\n{stdout}"));
    payload["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|row| {
            (
                row["symbol"]["name"].as_str().unwrap_or("").to_string(),
                row.get("citation").cloned(),
                row.get("gaps").cloned(),
            )
        })
        .collect()
}

#[test]
fn search_symbols_text_json_row_sets_identical() {
    let workspace = TempDir::new().expect("temp dir");
    setup(workspace.path());

    let (code, stdout, _) = run_cli(
        workspace.path(),
        &["mcp", "search_symbols", "query:parity_target"],
    );
    assert_eq!(code, 0, "text search");
    let text = text_rows(&stdout);
    assert!(!text.is_empty(), "text rows present\nstdout:\n{stdout}");

    let (code, stdout, _) = run_cli(
        workspace.path(),
        &["mcp", "search_symbols", "query:parity_target", "--json"],
    );
    assert_eq!(code, 0, "json search");
    let json = json_rows(&stdout);
    let names: Vec<String> = json.iter().map(|(name, _, _)| name.clone()).collect();
    assert_eq!(text, names, "text and JSON row sets identical");
    // Citations ride on both renders for the same rows.
    assert!(stdout.contains("\"citation\""), "JSON rows carry citations");
    for (_, citation, _) in &json {
        let citation = citation.as_ref().expect("citation present");
        assert!(
            citation.get("line").is_none(),
            "citations carry no line numbers"
        );
    }
}

#[test]
fn orientation_card_answers_on_both_surfaces() {
    let workspace = TempDir::new().expect("temp dir");
    setup(workspace.path());

    let (code, stdout, _) = run_cli(
        workspace.path(),
        &[
            "mcp",
            "semantic_search_with_context",
            "query:project layout overview",
        ],
    );
    assert_eq!(code, 0, "text card");
    assert!(
        stdout.contains("Project:"),
        "text serves the card\nstdout:\n{stdout}"
    );
    assert!(
        !stdout.contains("Semantic search failed"),
        "card needs no vectors"
    );

    let (code, stdout, _) = run_cli(
        workspace.path(),
        &[
            "mcp",
            "semantic_search_with_context",
            "query:project layout overview",
            "--json",
        ],
    );
    assert_eq!(code, 0, "json card");
    let payload: Value = serde_json::from_str(&stdout).expect("json envelope");
    assert!(
        payload["data"].get("layout").is_some(),
        "JSON serves the card\nstdout:\n{stdout}"
    );
}

#[test]
fn off_switch_restores_legacy_bytes_on_both_surfaces() {
    let workspace = TempDir::new().expect("temp dir");
    setup(workspace.path());

    // Text: the flag-off path never serves a card. Semantic search is
    // disabled in this fixture, so legacy bytes are the degraded error.
    let (code, stdout, _) = run_cli(
        workspace.path(),
        &[
            "mcp",
            "semantic_search_with_context",
            "query:project layout overview",
            "--no-intent",
        ],
    );
    assert!(!stdout.contains("Project:"), "flag off serves legacy bytes");
    assert!(
        stdout.contains("Semantic search is not enabled"),
        "legacy degraded path intact, exit {code}\nstdout:\n{stdout}"
    );

    // JSON: the flag-off path skips the card envelope for the legacy error.
    let (code, stdout, _) = run_cli(
        workspace.path(),
        &[
            "mcp",
            "semantic_search_with_context",
            "query:project layout overview",
            "--no-intent",
            "--json",
        ],
    );
    let payload: Value = serde_json::from_str(&stdout).expect("json envelope");
    assert!(
        payload["data"].get("layout").is_none(),
        "no card when intent is off"
    );
    assert_ne!(code, 0, "legacy error exit preserved");
}
