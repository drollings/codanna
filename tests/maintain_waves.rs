//! Wave loop: fixpoint, escalation, breaker, and witness.

use codanna::config::Settings;
use codanna::maintain::{ClippyDiagnostic, ClippyReport, ClippyRunner, WaveCtx, run_fix_waves};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn settings() -> Arc<Settings> {
    Arc::new(Settings::default())
}

/// Package fixture: tempdir with Cargo.toml plus one Rust file.
fn fixture(content: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("Cargo.toml"),
        "[package]\nname = \"w\"\nedition = \"2021\"\n",
    )
    .expect("manifest");
    let src = dir.path().join("src");
    std::fs::create_dir_all(&src).expect("srcdir");
    let file = src.join("lib.rs");
    std::fs::write(&file, content).expect("fixture");
    let canonical = file.canonicalize().expect("canonical");
    (dir, canonical)
}

fn clippy_stub(calls: Arc<AtomicUsize>, diagnostics: Vec<ClippyDiagnostic>) -> ClippyRunner {
    Arc::new(move |_package: &Path| {
        calls.fetch_add(1, Ordering::SeqCst);
        Ok(ClippyReport {
            exit_ok: true,
            stderr: String::new(),
            diagnostics: diagnostics.clone(),
        })
    })
}

fn needless_return_diag() -> ClippyDiagnostic {
    // `fn a() -> i32 {\n    return 1;\n}\n`: `return ` spans 20..27.
    ClippyDiagnostic {
        code: Some("clippy::needless_return".to_string()),
        level: "warning".to_string(),
        message: "needless `return`".to_string(),
        rendered: Some("needless return".to_string()),
        line: Some(2),
        span_start: Some(20),
        span_end: Some(27),
        files: vec!["src/lib.rs".to_string()],
        suggestions: vec![codanna::maintain::Suggestion {
            file: "src/lib.rs".to_string(),
            start: 20,
            end: 27,
            replacement: String::new(),
        }],
    }
}

fn ctx<'a>(
    mechanical: &'a [String],
    clippy: ClippyRunner,
    dir: &tempfile::TempDir,
    max_waves: usize,
    max_attempts: u32,
    max_bytes: usize,
) -> WaveCtx<'a> {
    WaveCtx {
        journal_dir: dir.path().join("maintain"),
        settings: settings(),
        protected_globs: &[],
        max_attempts,
        max_waves,
        mechanical_classes: mechanical,
        requires_approval: &[],
        max_bytes,
        max_changed_lines: 200,
        clippy,
        decide: None,
        resolve_import: None,
    }
}

#[test]
fn maintain_waves_d2_fixpoint_converges() {
    // `return 1;` with a MachineApplicable removal: D2 keeps the
    // patch, the next wave measures clean, the witness confirms.
    let (_dir, file) = fixture("fn a() -> i32 {\n    return 1;\n}\n");
    let dir = tempfile::tempdir().expect("tempdir");
    let calls = Arc::new(AtomicUsize::new(0));
    let first = needless_return_diag();
    let clippy = {
        let calls = Arc::clone(&calls);
        Arc::new(move |_package: &Path| {
            let n = calls.fetch_add(1, Ordering::SeqCst);
            Ok(ClippyReport {
                exit_ok: true,
                stderr: String::new(),
                diagnostics: if n == 0 {
                    vec![first.clone()]
                } else {
                    Vec::new()
                },
            })
        })
    };
    let mechanical = vec!["rustfmt".to_string(), "clippy-fix".to_string()];
    let report = run_fix_waves(
        std::slice::from_ref(&file),
        &ctx(&mechanical, clippy, &dir, 5, 3, 100_000),
    );
    assert_eq!(report.fixed, 1, "one D2 keep: {report:?}");
    assert!(report.escalated.is_empty());
    assert!(report.stopped.is_none());
    assert!(report.witness_clean, "{report:?}");
    let live = std::fs::read_to_string(&file).expect("kept file reads");
    assert_eq!(live, "fn a() -> i32 {\n    1;\n}\n");
}

#[test]
fn maintain_waves_unshaped_error_escalates() {
    let (_dir, file) = fixture("fn a(x: u8) -> u8 {\n    x + \"s\"\n}\n");
    let dir = tempfile::tempdir().expect("tempdir");
    let diag = ClippyDiagnostic {
        code: Some("E0308".to_string()),
        level: "error".to_string(),
        message: "mismatched types".to_string(),
        rendered: Some("mismatched types".to_string()),
        line: Some(2),
        span_start: None,
        span_end: None,
        files: vec!["src/lib.rs".to_string()],
        suggestions: Vec::new(),
    };
    let clippy = clippy_stub(Arc::new(AtomicUsize::new(0)), vec![diag]);
    let mechanical = vec!["rustfmt".to_string(), "clippy-fix".to_string()];
    let report = run_fix_waves(
        std::slice::from_ref(&file),
        &ctx(&mechanical, clippy, &dir, 5, 3, 100_000),
    );
    assert_eq!(report.escalated.len(), 1);
    assert!(report.escalated[0].reason.contains("human"));
    assert!(!report.witness_clean);
}

#[test]
fn maintain_waves_breaker_stops_dead_waves() {
    // Every patch fails the byte cap, so every wave is dead: the
    // breaker names the stop instead of burning the wave budget.
    let (_dir, file) = fixture("fn a() -> i32 {\n    return 1;\n}\n");
    let dir = tempfile::tempdir().expect("tempdir");
    let clippy = clippy_stub(Arc::new(AtomicUsize::new(0)), vec![needless_return_diag()]);
    let mechanical = vec!["clippy-fix".to_string()];
    let report = run_fix_waves(
        std::slice::from_ref(&file),
        &ctx(&mechanical, clippy, &dir, 10, 100, 10),
    );
    assert_eq!(report.waves_run, 3, "breaker trips at three dead waves");
    assert!(
        report
            .stopped
            .is_some_and(|stop| stop.contains("repeated passes with no progress"))
    );
}

#[test]
fn maintain_waves_exit_code_contract() {
    use codanna::io::ExitCode;
    let (_dir, file) = fixture("fn a() -> i32 {\n    1\n}\n");
    let dir = tempfile::tempdir().expect("tempdir");
    let clippy = clippy_stub(Arc::new(AtomicUsize::new(0)), Vec::new());
    let mechanical = vec!["rustfmt".to_string(), "clippy-fix".to_string()];
    let report = run_fix_waves(
        std::slice::from_ref(&file),
        &ctx(&mechanical, clippy, &dir, 5, 3, 100_000),
    );
    assert_eq!(report.exit_code(), ExitCode::Success);
    assert!(report.witness_clean);
}
