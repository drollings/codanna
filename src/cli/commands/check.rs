//! Check command - read-only format + clippy findings over Rust sources.
//!
//! Never writes: it reports what the fix loop would do, in text or
//! JSON, and exits nonzero when findings remain.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::config::Settings;
use crate::indexing::IndexFacade;
use crate::indexing::freshness::{FreshnessStore, StoreState};
use crate::io::ExitCode;

/// Arguments for the check command.
pub struct CheckArgs {
    /// Files or directories (empty = dirty set from receipts).
    pub paths: Vec<PathBuf>,
    /// Machine-readable output.
    pub json: bool,
}

/// One reported finding.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CheckFinding {
    /// File path, as passed in.
    pub file: String,
    /// `format` or the lint/error code.
    pub kind: String,
    /// 1-based line, when attributed.
    pub line: Option<u32>,
    /// Human-readable detail.
    pub message: String,
}

/// Resolve the file set: explicit paths (files directly, directories
/// walked for Rust sources with repo ignore rules), or the dirty set
/// from freshness receipts when no paths are given.
pub(crate) fn resolve_scope(
    paths: &[PathBuf],
    indexer: &IndexFacade,
    config: &Settings,
) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    if !paths.is_empty() {
        let walker_settings = Arc::new(config.clone());
        let walker = crate::indexing::FileWalker::new(walker_settings);
        for path in paths {
            if path.is_file() {
                if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                files.push(canonical_or(path));
            } else if path.is_dir() {
                files.extend(
                    walker
                        .walk(path)
                        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("rs"))
                        .map(|p| canonical_or(&p)),
                );
            } else {
                return Err(format!("Path does not exist: {}", path.display()));
            }
        }
    } else {
        files.extend(dirty_set(indexer, config));
    }
    files.sort();
    files.dedup();
    Ok(files)
}

pub(crate) fn canonical_or(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

/// Dirty set from receipts: files the index considers added, modified,
/// or pending. A torn store falls back to walking indexed roots.
fn dirty_set(indexer: &IndexFacade, config: &Settings) -> Vec<PathBuf> {
    let root = config
        .workspace_root
        .clone()
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    if let StoreState::Clean(store) = FreshnessStore::open(&config.index_path, true) {
        let keys = store.keys();
        if let Ok(diff) = store.classify_all(&root, &keys) {
            return diff
                .reprocess()
                .into_iter()
                .map(|key| canonical_or(&root.join(&key)))
                .filter(|path| {
                    path.extension().and_then(|e| e.to_str()) == Some("rs") && path.is_file()
                })
                .collect();
        }
    }
    let walker = crate::indexing::FileWalker::new(Arc::new(config.clone()));
    let mut files = Vec::new();
    for indexed in indexer.get_indexed_paths() {
        let base = if indexed.is_absolute() {
            indexed.clone()
        } else {
            root.join(indexed)
        };
        if base.is_file() {
            files.push(canonical_or(&base));
        } else {
            files.extend(
                walker
                    .walk(&base)
                    .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("rs"))
                    .map(|p| canonical_or(&p)),
            );
        }
    }
    files
}

/// Run the check command: format status plus clippy diagnostics per
/// affected package. Read-only; findings exit nonzero.
pub fn run(args: CheckArgs, indexer: &IndexFacade, config: &Settings) -> ExitCode {
    if let Err(e) = config.maintain.validate() {
        eprintln!("Error: maintain config invalid: {e}");
        return ExitCode::ConfigError;
    }
    let files = match resolve_scope(&args.paths, indexer, config) {
        Ok(files) => files,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::GeneralError;
        }
    };
    if files.is_empty() {
        let message = "check: no Rust files in scope (nothing changed since the last index; pass explicit paths to check specific files)";
        if args.json {
            println!("{}", serde_json::json!({"files": 0, "findings": []}));
        } else {
            println!("{message}");
        }
        return ExitCode::Success;
    }
    if which_tool("rustfmt").is_none() {
        eprintln!("Error: rustfmt not found on PATH; format status cannot be certified");
        return ExitCode::BlockingError;
    }
    let cargo_ok = which_tool("cargo").is_some();

    let mut findings: Vec<CheckFinding> = Vec::new();
    for path in &files {
        if crate::maintain::rustfmt_check_ok(path, &read_live(path)) == Some(false) {
            findings.push(CheckFinding {
                file: path.to_string_lossy().into_owned(),
                kind: "format".to_string(),
                line: None,
                message: "file is not rustfmt-clean".to_string(),
            });
        }
    }
    let mut packages: Vec<PathBuf> = files
        .iter()
        .filter_map(|path| crate::maintain::package_root(path))
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    packages.sort();
    let format_only = files
        .iter()
        .filter(|path| crate::maintain::package_root(path).is_none())
        .count();
    if !cargo_ok && !packages.is_empty() {
        eprintln!("Error: cargo not found on PATH; clippy diagnostics cannot be certified");
        return ExitCode::BlockingError;
    }
    for package in &packages {
        match crate::maintain::run_clippy(package) {
            Ok(report) => {
                for (name, indices) in crate::maintain::attribute_diagnostics(&report, package) {
                    for index in indices {
                        if let Some(diag) = report.diagnostics.get(index) {
                            findings.push(CheckFinding {
                                file: name.to_string_lossy().into_owned(),
                                kind: diag.code.clone().unwrap_or_else(|| diag.level.clone()),
                                line: diag.line,
                                message: diag.message.clone(),
                            });
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!(
                    "Error: clippy failed for {}: {e}",
                    package.to_string_lossy()
                );
                return ExitCode::BlockingError;
            }
        }
    }

    if args.json {
        println!(
            "{}",
            serde_json::json!({"files": files.len(), "findings": findings})
        );
    } else {
        for finding in &findings {
            match finding.line {
                Some(line) => println!(
                    "{}:{line}: [{}] {}",
                    finding.file, finding.kind, finding.message
                ),
                None => println!("{}: [{}] {}", finding.file, finding.kind, finding.message),
            }
        }
        if format_only > 0 {
            println!(
                "note: {format_only} file(s) have no owning package (format only, clippy skipped)"
            );
        }
        if findings.is_empty() {
            println!("check: {} file(s) clean", files.len());
        } else {
            println!(
                "check: {} finding(s) in {} file(s)",
                findings.len(),
                files.len()
            );
        }
    }
    if findings.is_empty() {
        ExitCode::Success
    } else {
        ExitCode::GeneralError
    }
}

fn read_live(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

fn which_tool(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(name))
            .find(|candidate| candidate.is_file())
    })
}
