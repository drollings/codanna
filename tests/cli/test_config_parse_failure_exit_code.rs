//! Exit-code contract for a settings file that fails to parse.
//!
//! `Settings::load` treats a missing file as defaults, so a load error means
//! an existing `.codanna/settings.toml` did not parse. That is
//! `ExitCode::ConfigError` (6) for every command that loads settings, and
//! `init --force` stays reachable as the recovery.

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

#[test]
fn settings_parse_failure_exits_config_error_and_init_force_recovers() {
    let workspace = TempDir::new().expect("temp dir");
    let ws = workspace.path();

    let (code, stdout, stderr) = run_cli(ws, &["init"]);
    assert_eq!(
        code, 0,
        "init should succeed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let settings_path = ws.join(".codanna").join("settings.toml");
    let mut settings = std::fs::read_to_string(&settings_path).expect("init writes settings.toml");
    assert!(
        settings.lines().any(|line| line == "[indexing]"),
        "fixture precondition: init emits an [indexing] table header\n{settings}"
    );
    settings.push_str("\n[indexing]\n");
    std::fs::write(&settings_path, settings).expect("write duplicate-table settings");

    // Both commands exit at config load; `documents list` never reaches
    // its store, so no Tantivy directory is opened from this test.
    for args in [&["documents", "list"][..], &["config"][..]] {
        let (code, stdout, stderr) = run_cli(ws, args);
        assert_eq!(
            code, 6,
            "{args:?} on an unparsable settings file\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            stderr.contains("Configuration error"),
            "stderr names the configuration error for {args:?}\nstderr:\n{stderr}"
        );
        assert!(
            stderr.contains("codanna init --force"),
            "stderr names the recovery for {args:?}\nstderr:\n{stderr}"
        );
        assert!(
            !stderr.contains("Using default configuration"),
            "a parse failure is not a fallback to defaults for {args:?}\nstderr:\n{stderr}"
        );
    }

    let (code, stdout, stderr) = run_cli(ws, &["init", "--force"]);
    assert_eq!(
        code, 0,
        "init --force must stay reachable on an unparsable settings file\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let (code, stdout, stderr) = run_cli(ws, &["config"]);
    assert_eq!(
        code, 0,
        "config after recovery\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

/// Fail-closed validation: each invalid setting exits non-zero and names
/// the setting, the offending value, and the accepted range. `init` writes
/// only `[indexing]`, so new tables append cleanly; the `[indexing]` key
/// continues the existing table instead of re-declaring it.
#[test]
fn settings_validation_failures_exit_nonzero_naming_setting_and_range() {
    // (appended TOML, setting name, accepted-range hint)
    let cases: &[(&str, &str, &str)] = &[
        (
            "[maintain]\nmax_waves = 0\n",
            "maintain",
            "greater than zero",
        ),
        (
            "tantivy_heap_mb = 5\n",
            "indexing.tantivy_heap_mb",
            "at least 15",
        ),
        (
            "[server]\nmode = \"ftp\"\n",
            "server.mode",
            "'stdio', 'http', 'https'",
        ),
        (
            "[logging]\ndefault = \"verbose\"\n",
            "logging.default",
            "'error', 'warn', 'info', 'debug', 'trace'",
        ),
        (
            "[logging.modules]\npipeline = \"noisy\"\n",
            "logging.modules.pipeline",
            "'error', 'warn', 'info', 'debug', 'trace'",
        ),
        (
            "[semantic_search]\nthreshold = 1.5\n",
            "semantic_search.threshold",
            "[0, 1]",
        ),
        (
            "[mcp]\nmax_context_size = 0\n",
            "mcp.max_context_size",
            "greater than zero",
        ),
    ];
    for (snippet, setting, range) in cases {
        let workspace = TempDir::new().expect("temp dir");
        let (code, _, _) = run_cli(workspace.path(), &["init"]);
        assert_eq!(code, 0, "init should succeed for {setting}");
        let settings_path = workspace.path().join(".codanna").join("settings.toml");
        let mut settings =
            std::fs::read_to_string(&settings_path).expect("init writes settings.toml");
        settings.push('\n');
        settings.push_str(snippet);
        std::fs::write(&settings_path, settings).expect("write invalid settings");

        let (code, stdout, stderr) = run_cli(workspace.path(), &["config"]);
        assert_eq!(
            code, 6,
            "{setting} must fail closed\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            stderr.contains("Configuration error"),
            "stderr names the configuration error for {setting}\nstderr:\n{stderr}"
        );
        assert!(
            stderr.contains(setting),
            "message names the setting {setting}\nstderr:\n{stderr}"
        );
        assert!(
            stderr.contains(range),
            "message names the accepted range for {setting}\nstderr:\n{stderr}"
        );
    }
}

#[test]
fn fully_valid_config_still_exits_zero() {
    let workspace = TempDir::new().expect("temp dir");
    let (code, stdout, stderr) = run_cli(workspace.path(), &["init"]);
    assert_eq!(
        code, 0,
        "init should succeed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let (code, stdout, stderr) = run_cli(workspace.path(), &["config"]);
    assert_eq!(
        code, 0,
        "valid config exits 0\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}
