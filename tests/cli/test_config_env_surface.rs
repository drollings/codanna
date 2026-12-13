//! Env override surface: the `CODANNA_` prefix wins, the `CI_` prefix is a
//! deprecation shim, the prefix match is case-sensitive, unknown keys warn
//! instead of failing startup, and array keys explain themselves.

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

fn run_cli_env(
    workspace: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
) -> (i32, String, String) {
    let bin = codanna_binary();
    let test_home = workspace.join(".home");
    std::fs::create_dir_all(&test_home).expect("create test home");
    let mut cmd = Command::new(&bin);
    cmd.args(args)
        .current_dir(workspace)
        .env("HOME", &test_home);
    // Scrub any ambient CI_/CODANNA_ overrides so the harness is hermetic;
    // then apply exactly the case under test.
    for (key, _) in std::env::vars() {
        if key.starts_with("CI_")
            || key.starts_with("ci_")
            || key.starts_with("Ci_")
            || key.starts_with("CODANNA_")
            || key.starts_with("codanna_")
        {
            cmd.env_remove(&key);
        }
    }
    for (key, value) in envs {
        cmd.env(key, value);
    }
    let output = cmd.output().expect("run codanna CLI");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

fn write_settings(workspace: &Path) {
    let codanna_dir = workspace.join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create .codanna");
    std::fs::write(
        codanna_dir.join("settings.toml"),
        "index_path = \".codanna/index\"\n",
    )
    .expect("write settings");
}

/// GitLab exports `CI_SERVER` (and friends) in every job: none of them may
/// break startup, and none may redirect the index.
#[test]
fn gitlab_ci_vars_no_longer_break_startup() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    for vars in [
        vec![("CI_SERVER", "yes")],
        vec![
            ("CI_SERVER", "yes"),
            ("CI_PROJECT_ID", "123"),
            ("CI_COMMIT_SHA", "abc"),
            ("CI_PIPELINE_ID", "7"),
            ("CI_JOB_ID", "9"),
            ("CI_API_V4_URL", "https://example.invalid/api"),
        ],
    ] {
        let owned: Vec<(String, String)> = vars
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let refs: Vec<(&str, &str)> = owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let (code, stdout, stderr) = run_cli_env(workspace.path(), &["list-dirs"], &refs);
        assert_eq!(
            code, 0,
            "GitLab CI vars must not break startup for {vars:?}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }
}

/// `CODANNA_INDEX_PATH` wins over the project layer, with provenance `env`.
#[test]
fn codanna_index_path_wins_with_env_provenance() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    let elsewhere = workspace.path().join("elsewhere-index");
    let elsewhere_str = elsewhere.to_string_lossy().to_string();
    let (code, stdout, stderr) = run_cli_env(
        workspace.path(),
        &["config", "--sources"],
        &[("CODANNA_INDEX_PATH", elsewhere_str.as_str())],
    );
    assert_eq!(
        code, 0,
        "env override must apply\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let index_line = stdout
        .lines()
        .find(|l| l.trim_start().starts_with("index_path"))
        .unwrap_or_else(|| panic!("sources names index_path\nstdout:\n{stdout}"));
    assert!(
        index_line.contains("env"),
        "override reports provenance env: {index_line}\nstdout:\n{stdout}"
    );
}

/// An unknown `CODANNA_*` key warns and does not fail startup.
#[test]
fn unknown_codanna_key_warns_instead_of_failing() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    let (code, stdout, stderr) = run_cli_env(
        workspace.path(),
        &["list-dirs"],
        &[("CODANNA_NO_SUCH_SETTING", "1")],
    );
    assert_eq!(
        code, 0,
        "unknown env key must not fail startup\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("CODANNA_NO_SUCH_SETTING"),
        "warning names the unknown key\nstderr:\n{stderr}"
    );
}

/// The prefix is case-sensitive: a lowercase variant no longer takes effect.
#[test]
fn case_variant_key_no_longer_takes_effect() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    let elsewhere = workspace.path().join("elsewhere-index");
    let elsewhere_str = elsewhere.to_string_lossy().to_string();
    for key in ["ci_index_path", "Ci_Index_Path"] {
        let (code, stdout, stderr) = run_cli_env(
            workspace.path(),
            &["config"],
            &[(key, elsewhere_str.as_str())],
        );
        assert_eq!(
            code, 0,
            "case-variant key must not break startup for {key}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            !stdout.contains(&elsewhere_str),
            "case-variant key {key} must not redirect the index\nstdout:\n{stdout}"
        );
    }
}

/// The `CI_` shim keeps working for one release, warning once per key.
#[test]
fn ci_prefix_shim_warns_once_and_still_applies() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    let elsewhere = workspace.path().join("elsewhere-index");
    let elsewhere_str = elsewhere.to_string_lossy().to_string();
    let (code, stdout, stderr) = run_cli_env(
        workspace.path(),
        &["config"],
        &[("CI_INDEX_PATH", elsewhere_str.as_str())],
    );
    assert_eq!(
        code, 0,
        "CI_ shim must keep applying\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains(&elsewhere_str),
        "CI_ shim still redirects the index\nstdout:\n{stdout}"
    );
    assert!(
        stderr.contains("CI_INDEX_PATH") && stderr.to_lowercase().contains("deprecat"),
        "shim warns once naming the key\nstderr:\n{stderr}"
    );
}

/// A scalar for a sequence-typed leaf is a one-element list under the
/// documented comma-separated form; a broken JSON-array form fails closed
/// naming the TOML path.
#[test]
fn array_valued_key_rejection_names_the_toml_path() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    // Single path: the documented one-element list applies cleanly.
    let (code, stdout, stderr) = run_cli_env(
        workspace.path(),
        &["config"],
        &[("CODANNA_INDEXING__INDEXED_PATHS", "/tmp/from-env")],
    );
    assert_eq!(
        code, 0,
        "a bare path is a one-element list\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("/tmp/from-env"),
        "the list applies\nstdout:\n{stdout}"
    );
    // Broken JSON-array form: fail closed, naming the TOML path.
    let (code, _stdout, stderr) = run_cli_env(
        workspace.path(),
        &["list-dirs"],
        &[("CODANNA_INDEXING__INDEXED_PATHS", "[\"/tmp/a\", broken")],
    );
    assert_ne!(
        code, 0,
        "a malformed array must fail closed"
    );
    assert!(
        stderr.contains("indexing.indexed_paths"),
        "rejection names the TOML path\nstderr:\n{stderr}"
    );
}

/// A CLI flag changes the effective value and `--sources` reports `cli`.
#[test]
fn cli_flag_reports_cli_provenance() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    let (code, stdout, stderr) = run_cli_env(
        workspace.path(),
        &["--no-ladder", "config", "--sources"],
        &[],
    );
    assert_eq!(
        code, 0,
        "config --sources works\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let line = stdout
        .lines()
        .find(|l| l.trim_start().starts_with("recall.ladder"))
        .unwrap_or_else(|| panic!("sources names recall.ladder\nstdout:\n{stdout}"));
    assert!(
        line.contains("cli"),
        "CLI flag reports cli: {line}\nstdout:\n{stdout}"
    );
}

/// An env key whose value equals the file value still reports `env`.
#[test]
fn env_equal_to_file_value_still_reports_env() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    let (code, stdout, stderr) = run_cli_env(
        workspace.path(),
        &["config", "--sources"],
        &[("CODANNA_INDEX_PATH", ".codanna/index")],
    );
    assert_eq!(
        code, 0,
        "config --sources works\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let line = stdout
        .lines()
        .find(|l| l.trim_start().starts_with("index_path"))
        .unwrap_or_else(|| panic!("sources names index_path\nstdout:\n{stdout}"));
    assert!(
        line.contains("env"),
        "equal-valued env override reports env: {line}\nstdout:\n{stdout}"
    );
}

/// A stripped user key reports `stripped`, not `defaults`.
#[test]
fn stripped_user_key_reports_stripped() {
    let workspace = TempDir::new().expect("temp dir");
    // Neither the project layer nor defaults name the key; the user layer
    // tries to set a checkout-local key and the strip drops it.
    let codanna_dir = workspace.path().join(".codanna");
    std::fs::create_dir_all(&codanna_dir).expect("create .codanna");
    std::fs::write(
        codanna_dir.join("settings.toml"),
        "[semantic_search]\nenabled = false\n",
    )
    .expect("write project settings");
    let user_dir = workspace.path().join(".home/.config/codanna");
    std::fs::create_dir_all(&user_dir).expect("create user config dir");
    std::fs::write(
        user_dir.join("settings.toml"),
        "index_path = \".codanna/other-index\"\n",
    )
    .expect("write user layer");
    let (code, stdout, stderr) = run_cli_env(workspace.path(), &["config", "--sources"], &[]);
    assert_eq!(
        code, 0,
        "config --sources works\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("project-local"),
        "strip warns\nstderr:\n{stderr}"
    );
    let line = stdout
        .lines()
        .find(|l| l.trim_start().starts_with("index_path"))
        .unwrap_or_else(|| panic!("sources names index_path\nstdout:\n{stdout}"));
    assert!(
        line.contains("stripped"),
        "stripped user key reports stripped: {line}\nstdout:\n{stdout}"
    );
}

/// `--no-user-config` reports the user layer as `[not consulted]`.
#[test]
fn no_user_config_reports_not_consulted() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    let (code, stdout, stderr) = run_cli_env(
        workspace.path(),
        &["--no-user-config", "config", "--sources"],
        &[],
    );
    assert_eq!(
        code, 0,
        "config --sources works\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let line = stdout
        .lines()
        .find(|l| l.trim_start().starts_with("user"))
        .unwrap_or_else(|| panic!("sources lists the user layer\nstdout:\n{stdout}"));
    assert!(
        line.contains("[not consulted]"),
        "skipped layer reports [not consulted]: {line}\nstdout:\n{stdout}"
    );
}

/// A numeric-looking value for a string-typed leaf stays a string: the
/// schema (default leaf type) wins over blind bool/int/float inference.
#[test]
fn numeric_looking_string_leaf_stays_string() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    let (code, stdout, stderr) = run_cli_env(
        workspace.path(),
        &["config"],
        &[("CODANNA_SEMANTIC_SEARCH__MODEL", "42")],
    );
    assert_eq!(
        code, 0,
        "string leaf must accept a numeric-looking override\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("42"),
        "override applies as a string\nstdout:\n{stdout}"
    );
}

/// A numeric leaf from env still parses as a number (control group).
#[test]
fn numeric_leaf_from_env_parses_as_number() {
    let workspace = TempDir::new().expect("temp dir");
    write_settings(workspace.path());
    let (code, stdout, stderr) = run_cli_env(
        workspace.path(),
        &["config"],
        &[("CODANNA_INDEXING__BATCH_SIZE", "777")],
    );
    assert_eq!(
        code, 0,
        "numeric override must apply\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("777"),
        "numeric leaf applies\nstdout:\n{stdout}"
    );
}
