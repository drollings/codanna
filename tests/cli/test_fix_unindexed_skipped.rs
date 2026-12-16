//! `codanna fix` never fixes files the index has never seen: they are
//! named in a notice and skipped, and the wave loop only runs when
//! indexed files remain. Output stays plain text — no spinners, no
//! progress bars.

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
    let debug_bin = manifest_dir.join("target/debug/codanna");
    if debug_bin.exists() {
        return debug_bin;
    }

    let status = Command::new("cargo")
        .args(["build", "--bin", "codanna"])
        .current_dir(&manifest_dir)
        .status()
        .expect("cargo build failed");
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

fn write_project(workspace: &Path) {
    let src = workspace.join("src");
    std::fs::create_dir_all(&src).expect("create src dir");
    std::fs::write(
        workspace.join("Cargo.toml"),
        "[package]\nname = \"w\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .expect("write manifest");
    // Deliberately misindented; rustfmt alone fixes it (no clippy needed).
    std::fs::write(src.join("lib.rs"), "pub fn indexed() -> i32 {\n1\n}\n")
        .expect("write indexed file");
    let codanna_dir = workspace.join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create .codanna");
    let src_abs = src.canonicalize().expect("src dir is resolvable");
    let src_path = toml_path(&src_abs);
    let settings = format!(
        "index_path = \".codanna/index\"\n\n[indexing]\nindexed_paths = [{src_path}]\n\n[semantic_search]\nenabled = false\n"
    );
    std::fs::write(codanna_dir.join("settings.toml"), settings).expect("write settings");
    // Settle before indexing: hot files are invisible to the dirty set.
    std::thread::sleep(std::time::Duration::from_secs(3));
}

fn toml_path(path: &Path) -> String {
    toml::Value::from(path.to_str().expect("path is UTF-8")).to_string()
}

#[test]
fn fix_reports_unindexed_files_and_only_fixes_indexed_ones() {
    let temp = TempDir::new().expect("temp workspace");
    let workspace = temp.path();
    write_project(workspace);

    let (exit, _, stderr) = run_cli(workspace, &["index", "src"]);
    assert_eq!(exit, 0, "seed index must succeed:\n{stderr}");

    // Dirty the indexed file after indexing; the new file stays unknown.
    // (Sleep past the 2s settle quantum: hot files are invisible to the
    // dirty set by design, and the test must not race it.)
    std::fs::write(
        workspace.join("src/lib.rs"),
        "pub fn indexed() -> i32 {\n1\n}\n// touched\n",
    )
    .expect("dirty the indexed file");
    std::fs::write(
        workspace.join("src/unindexed.rs"),
        "pub fn untouched() -> i32 {\n1\n}\n",
    )
    .expect("write unindexed file");
    std::thread::sleep(std::time::Duration::from_secs(3));
    let before = std::fs::read(workspace.join("src/unindexed.rs")).expect("read back");

    let (exit, stdout, stderr) = run_cli(workspace, &["fix"]);
    assert_eq!(exit, 0, "fix exits clean:\n{stdout}\n{stderr}");
    assert!(
        stderr.contains("not in the index"),
        "unindexed files are named, not fixed:\n{stderr}"
    );
    assert!(
        stderr.contains("unindexed.rs"),
        "notice names the file:\n{stderr}"
    );
    assert_eq!(
        std::fs::read(workspace.join("src/unindexed.rs")).expect("read back"),
        before,
        "unindexed file is byte-identical afterwards"
    );
    assert!(
        stdout.contains("1 formatted"),
        "the indexed file still gets fixed:\n{stdout}"
    );
    assert!(
        !stdout.contains('\r') && !stderr.contains('\r'),
        "plain text only, no progress redraws"
    );
}

#[test]
fn fix_with_only_unindexed_files_reports_and_skips_the_loop() {
    let temp = TempDir::new().expect("temp workspace");
    let workspace = temp.path();
    write_project(workspace);

    let (exit, _, stderr) = run_cli(workspace, &["index", "src"]);
    assert_eq!(exit, 0, "seed must succeed:\n{stderr}");

    // Nothing dirty and nothing indexed-but-new: the loop must not run.
    // (Sleep past the 2s settle quantum so the new file is visible.)
    std::fs::write(
        workspace.join("src/only_new.rs"),
        "pub fn fresh() -> i32 {\n    return 3;\n}\n",
    )
    .expect("write unindexed file");
    std::thread::sleep(std::time::Duration::from_secs(3));

    let (exit, stdout, stderr) = run_cli(workspace, &["fix", "--json"]);
    assert_eq!(
        exit, 0,
        "no indexed files is a clean result:\n{stdout}\n{stderr}"
    );
    let json: serde_json::Value =
        serde_json::from_str(&stdout).expect("stdout is one JSON document");
    let skipped = json["unindexed_skipped"]
        .as_array()
        .expect("machine-readable skipped list");
    assert!(
        skipped
            .iter()
            .any(|v| v.as_str().unwrap_or("").contains("only_new.rs")),
        "JSON names the skipped file: {json}"
    );
}
