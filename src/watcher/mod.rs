//! Unified file watcher system for automatic re-indexing.
//!
//! This module provides a single file watcher that routes events to
//! pluggable handlers for code files, documents, and configuration.
//!
//! # Architecture
//!
//! ```text
//! UnifiedWatcher
//!   - Single notify::RecommendedWatcher
//!   - Shared PathRegistry (interned paths)
//!   - Shared Debouncer
//!   - Routes events to handlers
//!         |
//!    +---------+---------+
//!    |         |         |
//! CodeHandler DocHandler ConfigHandler
//! ```

mod debouncer;
mod error;
mod handler;
pub mod handlers;
mod hot_reload;
mod path_registry;
mod unified;

pub use debouncer::Debouncer;
pub use error::WatchError;
pub use handler::{WatchAction, WatchHandler};
pub use hot_reload::{HotReloadWatcher, IndexStats};
pub use path_registry::PathRegistry;
pub use unified::{UnifiedWatcher, UnifiedWatcherBuilder, spawn_unified};

/// Layer files a stack-aware config watcher should track: the user file
/// (when it participates and exists) plus the project file (explicit or
/// discovered, when it exists). Missing files contribute nothing here —
/// their parent directories are watched unconditionally (see the config
/// handler's `watch_roots`), so a layer created after startup is observed
/// and the watched set is re-derived from the stack on every drain tick.
pub fn stack_watch_paths(
    explicit: Option<&std::path::Path>,
    include_user: bool,
) -> Vec<std::path::PathBuf> {
    let mut paths = Vec::new();
    if include_user {
        let user = crate::config::layered::user_config_path();
        if user.exists() {
            paths.push(user);
        }
    }
    let project = explicit.map(|p| p.to_path_buf()).or_else(|| {
        // Prefer the workspace-anchored file over a CWD walk when the
        // workspace is already known; fall back to discovery.
        crate::config::Settings::find_workspace_config()
    });
    if let Some(path) = project
        && path.exists()
        && !paths.contains(&path)
    {
        paths.push(path);
    }
    paths
}
