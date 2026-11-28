//! Rust toolchain shells: rustfmt for format, cargo clippy for
//! diagnostics. One clippy invocation per package per wave; files
//! outside any package get format only and never block convergence.

use std::path::{Path, PathBuf};
use std::process::Command;

/// One parsed clippy diagnostic message.
#[derive(Debug, Clone, Default)]
pub struct ClippyDiagnostic {
    /// Lint or error code (`clippy::needless_borrow`, `E0384`).
    pub code: Option<String>,
    /// Severity (`error`, `warning`).
    pub level: String,
    /// Human-readable message.
    pub message: String,
    /// Rendered diagnostic text for handoffs.
    pub rendered: Option<String>,
    /// 1-based source line of the primary span, when attributed.
    pub line: Option<u32>,
    /// Byte start of the primary span, when reported.
    pub span_start: Option<u64>,
    /// Byte end (exclusive) of the primary span, when reported.
    pub span_end: Option<u64>,
    /// Every file named by the diagnostic spans (package-relative).
    pub files: Vec<String>,
    /// Machine-applicable rewrite suggestions across spanned files.
    pub suggestions: Vec<crate::maintain::Suggestion>,
}

/// One package's clippy run.
#[derive(Debug, Clone, Default)]
pub struct ClippyReport {
    /// True when the toolchain exited successfully.
    pub exit_ok: bool,
    /// Raw stderr for package-level failures.
    pub stderr: String,
    /// Parsed diagnostics.
    pub diagnostics: Vec<ClippyDiagnostic>,
}

/// Walk up from a source file to the package root (Cargo.toml owner).
#[must_use]
pub fn package_root(path: &Path) -> Option<PathBuf> {
    let mut dir = if path.is_file() {
        path.parent()?.to_path_buf()
    } else {
        path.to_path_buf()
    };
    loop {
        if dir.join("Cargo.toml").is_file() {
            return Some(dir);
        }
        if !dir.pop() {
            return None;
        }
    }
}

/// Package edition from its manifest; detached files default to 2021.
#[must_use]
pub fn package_edition(package: &Path) -> String {
    std::fs::read_to_string(package.join("Cargo.toml"))
        .ok()
        .and_then(|body| {
            body.lines().find_map(|line| {
                let line = line.trim();
                line.strip_prefix("edition")
                    .and_then(|rest| rest.trim().strip_prefix('='))
                    .map(|value| value.trim().trim_matches(['"', '\'']).to_string())
            })
        })
        .filter(|edition| !edition.is_empty())
        .unwrap_or_else(|| "2021".to_string())
}

/// Walk up from a source file to the rustfmt config owner.
#[must_use]
pub fn find_rustfmt_config(path: &Path) -> Option<PathBuf> {
    let mut dir = if path.is_file() {
        path.parent()?.to_path_buf()
    } else {
        path.to_path_buf()
    };
    for _ in 0..8 {
        for name in ["rustfmt.toml", ".rustfmt.toml"] {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        if !dir.pop() {
            return None;
        }
    }
    None
}

/// rustfmt config keys that alter prose: with any enabled, formatted
/// comments may move, so matches route to human review, never the loop.
#[must_use]
pub fn prose_pressure_keys(config_text: &str) -> Vec<String> {
    [
        "wrap_comments",
        "normalize_comments",
        "format_code_in_doc_comments",
        "format_strings",
    ]
    .into_iter()
    .filter(|key| {
        config_text.lines().any(|line| {
            let line = line.trim_start();
            !line.starts_with('#') && line.starts_with(key) && line.contains("true")
        })
    })
    .map(str::to_string)
    .collect()
}

/// Edition rustfmt should use for one file: the owning package's
/// edition, or the detached default when no manifest owns it.
#[must_use]
pub fn rustfmt_edition_for(path: &Path) -> String {
    package_root(path)
        .map(|root| package_edition(&root))
        .unwrap_or_else(|| "2021".to_string())
}

/// Format text with rustfmt on stdin, resolving config from the file's
/// directory. `None` when the toolchain is missing or fails.
#[must_use]
pub fn rustfmt_format(path: &Path, text: &str) -> Option<String> {
    use std::io::Write;
    let edition = rustfmt_edition_for(path);
    let mut child = Command::new("rustfmt")
        .arg("--edition")
        .arg(&edition)
        .arg("--emit")
        .arg("stdout")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .current_dir(path.parent().unwrap_or(Path::new(".")))
        .spawn()
        .ok()?;
    child.stdin.take()?.write_all(text.as_bytes()).ok()?;
    let out = child.wait_with_output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// True when the text is already rustfmt-stable.
#[must_use]
pub fn rustfmt_check_ok(path: &Path, text: &str) -> Option<bool> {
    Some(rustfmt_format(path, text)? == text)
}

/// Format one file in place with its own rustfmt config.
pub fn rustfmt_file(path: &Path) -> std::io::Result<bool> {
    let status = Command::new("rustfmt")
        .arg("--edition")
        .arg(rustfmt_edition_for(path))
        .arg(path)
        .status()?;
    Ok(status.success())
}

/// Run `cargo clippy --message-format=json` for one package directory.
pub fn run_clippy(package: &Path) -> std::io::Result<ClippyReport> {
    let output = Command::new("cargo")
        .arg("clippy")
        .arg("--message-format=json")
        .arg("--manifest-path")
        .arg(package.join("Cargo.toml"))
        .output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let mut report = ClippyReport {
        exit_ok: output.status.success(),
        stderr,
        diagnostics: Vec::new(),
    };
    for line in stdout.lines() {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if value.get("reason").and_then(|r| r.as_str()) != Some("compiler-message") {
            continue;
        }
        let Some(message) = value.get("message") else {
            continue;
        };
        let code = message
            .get("code")
            .and_then(|code| code.get("code"))
            .and_then(|code| code.as_str())
            .map(str::to_string);
        let level = message
            .get("level")
            .and_then(|level| level.as_str())
            .unwrap_or("warning")
            .to_string();
        let text = message
            .get("message")
            .and_then(|message| message.as_str())
            .unwrap_or("")
            .to_string();
        let rendered = message
            .get("rendered")
            .and_then(|rendered| rendered.as_str())
            .map(str::to_string);
        let spans = message
            .get("spans")
            .and_then(|spans| spans.as_array())
            .cloned()
            .unwrap_or_default();
        let mut suggestions = Vec::new();
        let mut line = None;
        let mut span_start = None;
        let mut span_end = None;
        let mut files = Vec::new();
        for span in &spans {
            let file = span
                .get("file_name")
                .and_then(|name| name.as_str())
                .unwrap_or("")
                .to_string();
            if !file.is_empty() && !files.contains(&file) {
                files.push(file.clone());
            }
            if line.is_none() {
                line = span
                    .get("line_start")
                    .and_then(serde_json::Value::as_u64)
                    .map(|line| line as u32);
                span_start = span.get("byte_start").and_then(serde_json::Value::as_u64);
                span_end = span.get("byte_end").and_then(serde_json::Value::as_u64);
            }
            if let Some(suggestion) = crate::maintain::parse_clippy_span(span, &file) {
                suggestions.push(suggestion);
            }
        }
        report.diagnostics.push(ClippyDiagnostic {
            code,
            level,
            message: text,
            rendered,
            line,
            span_start,
            span_end,
            files,
            suggestions,
        });
    }
    Ok(report)
}

/// Attribute diagnostics to absolute wave files: package-relative span
/// names resolve against the package dir; every spanned file routes.
pub fn attribute_diagnostics(report: &ClippyReport, package: &Path) -> Vec<(PathBuf, Vec<usize>)> {
    let mut by_file: std::collections::HashMap<PathBuf, Vec<usize>> =
        std::collections::HashMap::new();
    for (index, diag) in report.diagnostics.iter().enumerate() {
        for file in &diag.files {
            by_file.entry(package.join(file)).or_default().push(index);
        }
        // Spanless rows never route to a file; they surface as package
        // failures through the witness instead of misattribution.
    }
    by_file.into_iter().collect()
}
