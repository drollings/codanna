//! Shared fixture support for CLI integration tests.

use std::path::Path;
use std::time::Duration;

/// How long the harness waits for the watcher-ready banner before failing.
///
/// Calibrated, not a round number: with the eager embedding load removed,
/// disabled-semantic startups reach the banner in ~1s warm (facade load +
/// store open without vectors + watcher build) and ~2-3s cold (first
/// tantivy open); the 30s bound holds ~10x headroom over the cold p99 while
/// keeping failure windows bounded. See
/// `tests/WATCHER_READY_CALIBRATION_20261213.md` for the distribution and
/// false-timeout rate (0 on the control group).
pub const WATCHER_READY_TIMEOUT: Duration = Duration::from_secs(30);

/// A TOML string literal for `path`, serialization-grade escaped
/// (quotes included). Hand-formatted interpolation breaks on Windows:
/// native separators in a TOML basic string parse as escape sequences.
pub fn toml_path_literal(path: &Path) -> String {
    toml::Value::from(path.to_str().expect("path is valid UTF-8")).to_string()
}
