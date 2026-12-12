//! Handler for configuration file changes.
//!
//! Watches the configuration stack and triggers directory indexing when
//! indexed_paths changes. Under the layered stack this means both the user
//! and project files: either layer can move the effective roots.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use tokio::sync::RwLock;

use crate::config::Settings;
use crate::watcher::{WatchAction, WatchError, WatchHandler};

/// Handler for configuration file changes.
///
/// Watches the layer files and detects changes to the *effective*
/// `indexed_paths`. Returns ReloadConfig action with added/removed
/// directories.
pub struct ConfigFileHandler {
    /// Layer files watched (user and/or project, whichever exist).
    settings_paths: Vec<PathBuf>,
    /// The explicit project file (`--config`), if startup used one.
    explicit: Option<PathBuf>,
    /// Whether the user layer participates in reloads.
    include_user: bool,
    /// Last known effective indexed_paths for diffing.
    last_indexed_paths: RwLock<HashSet<PathBuf>>,
}

impl ConfigFileHandler {
    /// Create a handler watching exactly one file, loaded hermetically.
    ///
    /// Legacy constructor: keeps single-file semantics for callers that
    /// manage their own layer (tests, one-shot tooling).
    pub fn new(settings_path: PathBuf) -> Result<Self, WatchError> {
        // Load initial indexed_paths
        let config = Settings::load_from(&settings_path).map_err(|e| WatchError::ConfigError {
            reason: format!("Failed to load config: {e}"),
        })?;

        let initial_paths: HashSet<PathBuf> = config.indexing.indexed_paths.into_iter().collect();

        Ok(Self {
            settings_paths: vec![settings_path],
            explicit: None,
            include_user: false,
            last_indexed_paths: RwLock::new(initial_paths),
        })
    }

    /// Create a handler over the configuration stack: the user layer (unless
    /// `include_user` is false, mirroring `--no-user-config`) plus the
    /// project layer (`explicit`, or the discovered workspace file).
    /// Reloads run through the same layered loader as startup, so the diff
    /// is always against the effective settings.
    pub fn new_with_stack(
        explicit: Option<PathBuf>,
        include_user: bool,
    ) -> Result<Self, WatchError> {
        let settings_paths =
            super::super::stack_watch_paths(explicit.as_deref(), include_user);
        let loaded =
            Settings::load_stack_with_provenance(explicit.as_deref(), include_user).map_err(
                |e| WatchError::ConfigError {
                    reason: format!("Failed to load config stack: {e}"),
                },
            )?;

        let initial_paths: HashSet<PathBuf> =
            loaded.settings.indexing.indexed_paths.into_iter().collect();

        Ok(Self {
            settings_paths,
            explicit,
            include_user,
            last_indexed_paths: RwLock::new(initial_paths),
        })
    }

    /// Compute diff between current and previous effective indexed_paths.
    async fn compute_diff(&self) -> Result<(Vec<PathBuf>, Vec<PathBuf>), WatchError> {
        // Reload the full stack, exactly as startup loads it.
        let loaded =
            Settings::load_stack_with_provenance(self.explicit.as_deref(), self.include_user)
                .map_err(|e| WatchError::ConfigError {
                    reason: format!("Failed to reload config: {e}"),
                })?;

        let new_paths: HashSet<PathBuf> =
            loaded.settings.indexing.indexed_paths.into_iter().collect();

        let last_paths = self.last_indexed_paths.read().await;

        // Compute added and removed
        let added: Vec<PathBuf> = new_paths.difference(&last_paths).cloned().collect();
        let removed: Vec<PathBuf> = last_paths.difference(&new_paths).cloned().collect();

        // Update stored paths if there were changes
        if !added.is_empty() || !removed.is_empty() {
            drop(last_paths);
            let mut write_lock = self.last_indexed_paths.write().await;
            *write_lock = new_paths;
        }

        Ok((added, removed))
    }
}

#[async_trait]
impl WatchHandler for ConfigFileHandler {
    fn name(&self) -> &str {
        "config"
    }

    fn matches(&self, path: &Path) -> bool {
        // Match any watched layer file.
        self.settings_paths.iter().any(|p| path == *p)
    }

    async fn tracked_paths(&self) -> Vec<PathBuf> {
        // Track every existing layer file.
        self.settings_paths.clone()
    }

    async fn on_modify(&self, _path: &Path) -> Result<WatchAction, WatchError> {
        // Small delay to ensure file write is complete
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        let (added, removed) = self.compute_diff().await?;

        if added.is_empty() && removed.is_empty() {
            // indexed_paths unchanged
            return Ok(WatchAction::None);
        }

        Ok(WatchAction::ReloadConfig { added, removed })
    }

    async fn on_delete(&self, _path: &Path) -> Result<WatchAction, WatchError> {
        // Config file deleted - nothing we can do
        // Log a warning but don't crash
        eprintln!("Warning: a watched config layer file was deleted");
        Ok(WatchAction::None)
    }
}
