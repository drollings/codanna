//! `prune` command: read-only dead-code report.
//!
//! `prune --deadcode` enumerates functions/methods with no callers outside
//! tests (plus unused public API and dispatched-unknown buckets) over the
//! whole index. `--dep <path>` (repeatable) registers dependent codebases
//! whose cross-crate uses rescue candidates. Never writes, never persists;
//! exits nonzero iff actionable dead remains (mirrors `check`).

use std::path::PathBuf;

use crate::dead_code::{collect_report_with_crate, exit_code, render_json, render_text};
use crate::indexing::IndexFacade;
use crate::io::ExitCode;

/// Arguments for the prune command.
pub struct PruneArgs {
    /// Enable dead-code reporting (the only prune mode today).
    pub deadcode: bool,
    /// Dependent workspace roots or index dirs (repeatable, unioned with
    /// `[dead-code] dependents` and deduped).
    pub dependents: Vec<PathBuf>,
    /// Machine-readable output.
    pub json: bool,
    /// Optional path filter (empty = whole index).
    pub paths: Vec<PathBuf>,
    /// Override for the local crate name (else `Cargo.toml`, else dir).
    pub crate_name: Option<String>,
}

pub fn run(args: PruneArgs, indexer: &IndexFacade) -> ExitCode {
    if !args.deadcode {
        eprintln!("Error: prune requires --deadcode (no other prune mode exists yet)");
        return ExitCode::GeneralError;
    }
    if let Err(e) = (crate::config::DeadCodeConfig {
        dependents: args.dependents.clone(),
        crate_name: args.crate_name.clone(),
    })
    .validate()
    {
        eprintln!("Error: dead-code config invalid: {e}");
        return ExitCode::ConfigError;
    }
    // Union CLI dependents and dedupe (config already merged by the caller).
    let mut dependents = args.dependents.clone();
    dependents.sort();
    dependents.dedup();
    let filter = if args.paths.is_empty() {
        None
    } else {
        Some(args.paths.as_slice())
    };
    let report =
        match collect_report_with_crate(indexer, &dependents, filter, args.crate_name.as_deref()) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("Error: prune failed: {e}");
                return ExitCode::GeneralError;
            }
        };
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&render_json(&report)).unwrap_or_default()
        );
    } else {
        println!("{}", render_text(&report));
    }
    exit_code(&report)
}
