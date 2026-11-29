//! Fix command - gated mechanical fix loop over Rust sources.
//!
//! Explicit invocation is the opt-in: the loop edits bytes, journals
//! every keep with its revert pre-image, formats fixed files on
//! success, and reindexes them. `--check` reports without writing;
//! `--revert` restores one kept edit unless live bytes moved.

use std::path::PathBuf;
use std::sync::Arc;

use crate::config::Settings;
use crate::display::tables::TableBuilder;
use crate::indexing::IndexFacade;
use crate::io::ExitCode;
use crate::maintain::maintain_dir;
use crate::storage::IndexPersistence;

/// Arguments for the fix command.
pub struct FixArgs {
    /// Files or directories (empty = dirty set from receipts).
    pub paths: Vec<PathBuf>,
    /// Report the plan without writing (same as check plus the plan).
    pub check: bool,
    /// Machine-readable output.
    pub json: bool,
    /// Wave budget override (default from settings).
    pub waves: Option<usize>,
    /// Revert a kept edit by journal id; writes nothing else.
    pub revert: Option<String>,
}

/// Run the fix command.
pub fn run(
    args: FixArgs,
    indexer: &mut IndexFacade,
    config: &Settings,
    persistence: &IndexPersistence,
) -> ExitCode {
    if let Err(e) = config.maintain.validate() {
        eprintln!("Error: maintain config invalid: {e}");
        return ExitCode::ConfigError;
    }
    if !config.maintain.enabled {
        eprintln!("Error: [maintain] is disabled; enable it to run fix");
        return ExitCode::BlockingError;
    }
    if let Some(id) = args.revert.as_deref() {
        return run_revert(id, indexer, config, persistence, args.json);
    }
    if args.check {
        let code = super::check::run(
            super::check::CheckArgs {
                paths: args.paths,
                json: args.json,
            },
            indexer,
            config,
        );
        if !args.json {
            let max_waves = args.waves.unwrap_or(config.maintain.max_waves);
            println!("fix: plan ready (up to {max_waves} passes); re-run without --check to apply");
        }
        return code;
    }
    run_waves(args, indexer, config, persistence)
}

/// Canonical absolute paths of every indexed file, for membership
/// tests. One scan instead of per-file index lookups.
fn indexed_set(indexer: &IndexFacade, config: &Settings) -> std::collections::HashSet<PathBuf> {
    let root = config
        .workspace_root
        .clone()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    indexer
        .get_all_indexed_paths()
        .into_iter()
        .map(|p| {
            let abs = if p.is_absolute() { p } else { root.join(p) };
            abs.canonicalize().unwrap_or(abs)
        })
        .collect()
}

/// Split resolved files into indexed (fixable) and unindexed.
/// The wave loop, the judges, and the import resolver all read the
/// index, so files it has never seen are reported, never fixed.
fn partition_indexed(
    files: Vec<PathBuf>,
    indexed: &std::collections::HashSet<PathBuf>,
) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut keep = Vec::new();
    let mut unindexed = Vec::new();
    for path in files {
        if indexed.contains(&path) {
            keep.push(path);
        } else {
            unindexed.push(path);
        }
    }
    (keep, unindexed)
}

/// Unindexed Rust files under the indexed roots: classify_all only
/// walks receipt keys, so brand-new files never enter the dirty set.
/// The wave loop must not fix them, but it must not swallow them
/// silently either — they join the notice, never the fix list.
fn discover_unindexed(
    indexer: &IndexFacade,
    config: &Settings,
    indexed: &std::collections::HashSet<PathBuf>,
    known: &std::collections::HashSet<PathBuf>,
) -> Vec<PathBuf> {
    use crate::indexing::FileWalker;
    let walker_settings = std::sync::Arc::new(config.clone());
    let walker = FileWalker::new(walker_settings);
    let mut found = Vec::new();
    for base in indexer.get_indexed_paths() {
        let base = if base.is_absolute() {
            base.clone()
        } else if let Some(root) = config.workspace_root.as_deref() {
            root.join(base)
        } else {
            base.clone()
        };
        let mut candidates = Vec::new();
        if base.is_file() {
            candidates.push(base);
        } else if base.is_dir() {
            candidates.extend(walker.walk(&base));
        }
        for path in candidates {
            if path.extension().and_then(|e| e.to_str()) != Some("rs") || !path.is_file() {
                continue;
            }
            let abs = super::check::canonical_or(&path);
            if !indexed.contains(&abs) && !known.contains(&abs) {
                found.push(abs);
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

/// Names for the unindexed notice, capped so a fresh checkout does
/// not dump hundreds of lines; the count is always exact.
fn notice_names(unindexed: &[PathBuf], cap: usize) -> String {
    let mut names: Vec<String> = unindexed
        .iter()
        .take(cap)
        .map(|p| p.display().to_string())
        .collect();
    if unindexed.len() > names.len() {
        names.push(format!("and {} more", unindexed.len() - names.len()));
    }
    names.join(", ")
}

/// Revert one kept edit: restores the pre-edit text unless live bytes
/// moved since the keep, then reindexes the file.
fn run_revert(
    id: &str,
    indexer: &mut IndexFacade,
    config: &Settings,
    persistence: &IndexPersistence,
    json: bool,
) -> ExitCode {
    let dir = maintain_dir(config.workspace_root.as_deref());
    let live_path = crate::maintain::read_reverts(&dir)
        .into_iter()
        .find(|record| record.id == id || record.id.starts_with(id))
        .map(|record| PathBuf::from(record.path));
    let Some(path) = live_path else {
        eprintln!("Error: no revert record for id {id}");
        return ExitCode::GeneralError;
    };
    let live = std::fs::read_to_string(&path).unwrap_or_default();
    match crate::maintain::revert_to_text(&dir, id, &live) {
        Ok(pre_text) => {
            if std::fs::write(&path, pre_text).is_err() {
                eprintln!("Error: could not write {}", path.display());
                return ExitCode::GeneralError;
            }
            reindex_saved(indexer, persistence, config, std::slice::from_ref(&path));
            let message = format!("reverted {} to its pre-edit text", path.display());
            if json {
                println!(
                    "{}",
                    serde_json::json!({"reverted": path.to_string_lossy(), "id": id})
                );
            } else {
                println!("fix: {message}");
            }
            ExitCode::Success
        }
        Err(conflict) => {
            eprintln!("Error: {}", conflict.reason);
            ExitCode::GeneralError
        }
    }
}

/// Wave loop over the scope, then format + reindex every kept file.
fn run_waves(
    args: FixArgs,
    indexer: &mut IndexFacade,
    config: &Settings,
    persistence: &IndexPersistence,
) -> ExitCode {
    let resolved = match super::check::resolve_scope(&args.paths, indexer, config) {
        Ok(files) => files,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::GeneralError;
        }
    };
    // One membership test for every path decision below.
    let indexed = indexed_set(indexer, config);
    let known: std::collections::HashSet<PathBuf> = resolved.iter().cloned().collect();
    let (files, mut unindexed) = partition_indexed(resolved, &indexed);
    // Brand-new files never enter the dirty set (receipts only walk
    // known keys), so discover them by walking the indexed roots —
    // but only when the user did not name an explicit scope.
    if args.paths.is_empty() {
        unindexed.extend(discover_unindexed(indexer, config, &indexed, &known));
        unindexed.sort();
        unindexed.dedup();
    }
    let unindexed_names: Vec<String> = unindexed.iter().map(|p| p.display().to_string()).collect();
    if !unindexed.is_empty() && !args.json {
        eprintln!(
            "fix: skipping {} file(s) not in the index (run `codanna index` first to include them): {}",
            unindexed.len(),
            notice_names(&unindexed, 10)
        );
    }
    if files.is_empty() {
        if unindexed.is_empty() {
            let message = "fix: no Rust files in scope changed since the last index; pass explicit paths to fix specific files)";
            if args.json {
                println!("{}", serde_json::json!({"waves_run": 0, "fixed": []}));
            } else {
                println!("{message}");
            }
        } else if args.json {
            println!(
                "{}",
                serde_json::json!({"waves_run": 0, "fixed": [], "unindexed_skipped": unindexed_names})
            );
        } else {
            println!("fix: no indexed files to fix");
        }
        return ExitCode::Success;
    }
    let max_waves = args.waves.unwrap_or(config.maintain.max_waves);
    if max_waves == 0 {
        eprintln!("Error: --waves must be greater than zero");
        return ExitCode::ConfigError;
    }

    let journal = maintain_dir(config.workspace_root.as_deref());
    let settings = Arc::new(config.clone());
    let clippy = Arc::new(|package: &std::path::Path| crate::maintain::run_clippy(package));
    let decide = build_decide_backend(config);
    // Import candidates come from the live index: exact-name symbol
    // hits map to full `use` paths. The resolver borrows the facade
    // for the wave loop only; the context drops before reindex below.
    let resolve_import: crate::maintain::ImportResolver<'_> = Box::new(|name: &str| {
        let mut out: Vec<String> = indexer
            .search(name, 20, None, None, None)
            .map(|rows| {
                rows.into_iter()
                    .filter(|row| row.name == name)
                    .map(|row| format!("{}::{}", row.module_path, row.name))
                    .collect()
            })
            .unwrap_or_default();
        out.sort();
        out.dedup();
        out
    });

    let report = {
        let ctx = crate::maintain::WaveCtx {
            journal_dir: journal,
            settings,
            protected_globs: &config.maintain.protected_globs,
            max_attempts: config.maintain.max_attempts,
            max_waves,
            mechanical_classes: &config.maintain.mechanical_classes,
            requires_approval: &config.maintain.requires_approval,
            max_bytes: config.maintain.max_bytes,
            max_changed_lines: config.maintain.max_changed_lines,
            clippy,
            decide,
            resolve_import: Some(resolve_import),
        };

        eprintln!("fix: checking and fixing {} file(s)...", files.len());
        crate::maintain::run_fix_waves(&files, &ctx)
    };

    // Format every kept file on success, then reindex what changed.
    let mut reindexed = 0usize;
    if !report.fixed_files.is_empty() {
        eprintln!(
            "fix: formatting and reindexing {} file(s)...",
            report.fixed_files.len()
        );
        for file in &report.fixed_files {
            let path = PathBuf::from(file);
            match crate::maintain::rustfmt_file(&path) {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!(
                        "warning: rustfmt left {} unformatted; keeping gated text",
                        path.display()
                    );
                }
                Err(e) => {
                    eprintln!(
                        "warning: rustfmt failed for {}: {e}; keeping gated text",
                        path.display()
                    );
                }
            }
            match indexer.index_file_with_force(&path, true) {
                Ok(result) => {
                    if !result.is_cached() {
                        reindexed += 1;
                    }
                }
                Err(e) => {
                    eprintln!("warning: reindex failed for {}: {e}", path.display());
                }
            }
        }
    }
    // Refresh every other checked file: a dirty file with nothing
    // fixable keeps a stale receipt (and stale index rows) unless it
    // is reindexed, so it would resurface in every future scope.
    // Force-reindexing converges the scope honestly; the embed cost
    // is bounded by the scope itself. Escalated and residual files
    // refresh the same way: held fixes still deserve fresh rows.
    let mut refreshed = 0usize;
    {
        let fixed: std::collections::HashSet<PathBuf> =
            report.fixed_files.iter().map(PathBuf::from).collect();
        let pending: Vec<&PathBuf> = files.iter().filter(|path| !fixed.contains(*path)).collect();
        if !pending.is_empty() {
            eprintln!("fix: refreshing {} unchanged file(s)...", pending.len());
            for path in pending {
                match indexer.index_file_with_force(path, true) {
                    Ok(result) => {
                        if !result.is_cached() {
                            refreshed += 1;
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "warning: refresh reindex failed for {}: {e}",
                            path.display()
                        );
                    }
                }
            }
        }
    }
    if reindexed + refreshed > 0 {
        if let Err(e) = persistence.save_facade(indexer) {
            eprintln!("Error: could not save index: {e}");
            return ExitCode::GeneralError;
        }
    }

    render_report(&report, reindexed, refreshed, &unindexed_names, args.json);
    report.exit_code()
}

/// Build the triage judge backend when the decision gate is active
/// in enforce posture. Shadow, disabled, or unconfigured backends
/// yield `None`: triage holds everything instead of judging on an
/// uncalibrated or absent signal.
fn build_decide_backend(config: &Settings) -> Option<crate::maintain::DecideCtx> {
    use std::sync::Arc;
    let decision = &config.models.decision;
    if !(decision.enabled && decision.mode == "enforce" && decision.validate().is_ok()) {
        return None;
    }
    let kind = crate::decision::decision_selection(config)?;
    let backend: Arc<dyn crate::decision::DecideBackend> =
        match crate::decision::backend_for_selection(kind, config) {
            Ok(judge) => Arc::from(
                judge
                    .with_point(crate::decision::DecisionPoint::TriageClass)
                    .into_boxed(),
            ),
            Err(_) => return None,
        };
    let twin: Option<Arc<dyn crate::decision::DecideBackend>> =
        match crate::decision::FluentBackend::for_settings(config) {
            Some(fluent) => Some(Arc::new(
                fluent.with_point(crate::decision::DecisionPoint::TriageClass),
            )),
            None => None,
        };
    Some(crate::maintain::DecideCtx {
        backend,
        twin,
        config: Arc::new(decision.clone()),
    })
}

/// Reindex saved files and persist the index.
fn reindex_saved(
    indexer: &mut IndexFacade,
    persistence: &IndexPersistence,
    config: &Settings,
    files: &[PathBuf],
) {
    let mut changed = 0usize;
    for path in files {
        match indexer.index_file_with_force(path, true) {
            Ok(result) => {
                if !result.is_cached() {
                    changed += 1;
                }
            }
            Err(e) => {
                eprintln!("warning: reindex failed for {}: {e}", path.display());
            }
        }
    }
    if changed > 0 {
        if let Err(e) = persistence.save_facade(indexer) {
            eprintln!("Error: could not save index: {e}");
        } else {
            eprintln!("Index saved to: {}", config.index_path.display());
        }
    }
}

/// Row sets driving both renders: fixed files plus escalated files, in
/// report order. Both surfaces read these; identity holds by construction.
pub fn report_rows(report: &crate::maintain::WaveReport) -> (Vec<String>, Vec<String>) {
    let fixed = report.fixed_files.clone();
    let escalated = report
        .escalated
        .iter()
        .map(|esc| esc.file.clone())
        .collect();
    (fixed, escalated)
}

/// Text render of the wave report, newline-joined.
pub fn render_report_text(
    report: &crate::maintain::WaveReport,
    reindexed: usize,
    refreshed: usize,
) -> String {
    let mut out = format!(
        "fix: {} pass(es), {} formatted, {} fixed ({} compile), {} reindexed, {} refreshed",
        report.waves_run,
        report.formatted,
        report.fixed,
        report.compile_fixed,
        reindexed,
        refreshed
    );
    if !report.escalated.is_empty() {
        let mut table =
            TableBuilder::new().set_headers(vec!["file", "reason", "lines", "fingerprint"]);
        for esc in &report.escalated {
            let lines = esc
                .lines
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            table = table.add_row(vec![
                esc.file.clone(),
                esc.reason.clone(),
                lines,
                esc.fingerprint.chars().take(12).collect(),
            ]);
        }
        out.push('\n');
        out.push_str(&table.build());
        for esc in &report.escalated {
            if !esc.detail.is_empty() {
                out.push_str(&format!(
                    "\n--- {} ---\n{}",
                    esc.file,
                    esc.detail.lines().take(20).collect::<Vec<_>>().join("\n")
                ));
            }
        }
    }
    if let Some(stop) = &report.stopped {
        out.push_str(&format!("\nfix: stopped: {stop}"));
    }
    if report.witness_clean {
        out.push_str("\nfix: final check clean");
    }
    out
}

/// JSON render of the wave report.
pub fn render_report_json(
    report: &crate::maintain::WaveReport,
    reindexed: usize,
    unindexed_skipped: &[String],
    refreshed: usize,
) -> serde_json::Value {
    serde_json::json!({
        "waves_run": report.waves_run,
        "formatted": report.formatted,
        "fixed": report.fixed,
        "compile_fixed": report.compile_fixed,
        "clippy_invocations": report.clippy_invocations,
        "reindexed": reindexed,
        "refreshed": refreshed,
        "unindexed_skipped": unindexed_skipped,
        "fixed_files": report.fixed_files,
        "stopped": report.stopped,
        "witness_clean": report.witness_clean,
        "residual": report.residual,
        "escalated": report.escalated.iter().map(|esc| serde_json::json!({
            "file": esc.file,
            "reason": esc.reason,
            "lines": esc.lines,
            "fingerprint": esc.fingerprint,
            "detail": esc.detail,
        })).collect::<Vec<_>>(),
        "package_failures": report.package_failures.iter().map(|failure| serde_json::json!({
            "package": failure.package,
            "detail": failure.detail,
        })).collect::<Vec<_>>(),
    })
}

/// Render the wave report: text table or structured JSON, same rows.
fn render_report(
    report: &crate::maintain::WaveReport,
    reindexed: usize,
    refreshed: usize,
    unindexed_skipped: &[String],
    json: bool,
) {
    if json {
        println!(
            "{}",
            render_report_json(report, reindexed, unindexed_skipped, refreshed)
        );
        return;
    }
    println!("{}", render_report_text(report, reindexed, refreshed));
}
