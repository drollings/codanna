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
    /// Construction-time layer snapshot (legacy single-file constructor).
    settings_paths: Vec<PathBuf>,
    /// Whether this handler recomputes its layer set from the stack.
    stack_mode: bool,
    /// The explicit project file (`--config`), if startup used one.
    explicit: Option<PathBuf>,
    /// Whether the user layer participates in reloads.
    include_user: bool,
    /// Last committed effective indexed_paths. Advanced only when the
    /// reload lane applies a diff, so writer contention retries against
    /// the un-advanced baseline instead of losing roots.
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
            stack_mode: false,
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
        let settings_paths = super::super::stack_watch_paths(explicit.as_deref(), include_user);
        let loaded = Settings::load_stack_with_provenance(explicit.as_deref(), include_user)
            .map_err(|e| WatchError::ConfigError {
                reason: format!("Failed to load config stack: {e}"),
            })?;

        let initial_paths: HashSet<PathBuf> =
            loaded.settings.indexing.indexed_paths.into_iter().collect();

        Ok(Self {
            settings_paths,
            stack_mode: true,
            explicit,
            include_user,
            last_indexed_paths: RwLock::new(initial_paths),
        })
    }

    /// Layer files as of right now: the user layer (when it participates)
    /// plus the project layer (explicit, or the discovered workspace file).
    /// Recomputed per call so layers created after startup are covered.
    /// Relative paths absolutize against the process working directory,
    /// matching how the loader consumes `--config`.
    fn current_layer_paths(&self) -> Vec<PathBuf> {
        let mut paths = if !self.stack_mode {
            self.settings_paths.clone()
        } else {
            let mut stack_paths = Vec::new();
            if self.include_user {
                stack_paths.push(crate::config::layered::user_config_path());
            }
            let project = self
                .explicit
                .clone()
                .or_else(Settings::find_workspace_config);
            if let Some(path) = project
                && !stack_paths.iter().any(|p| p == &path)
            {
                stack_paths.push(path);
            }
            stack_paths
        };
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        for path in &mut paths {
            if path.is_relative() {
                *path = cwd.join(&*path);
            }
        }
        paths
    }

    /// Canonicalize best-effort: vanished layer files (deletion events)
    /// have no canonical form, so they compare by raw path instead.
    fn canonical_or_raw(path: &Path) -> PathBuf {
        path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
    }

    /// Canonical layer paths for event comparison. Canonicalizing both
    /// sides fixes the relative-`--config` case, where events arrive
    /// absolute while the startup line prints the relative path.
    fn canonical_layers(&self) -> Vec<PathBuf> {
        self.current_layer_paths()
            .iter()
            .map(|p| Self::canonical_or_raw(p))
            .collect()
    }

    /// Compute diff between current and committed effective indexed_paths.
    /// Read-only: the baseline advances only when the reload lane applies
    /// the diff, so contention retries against the same baseline.
    async fn compute_diff(&self) -> Result<(Vec<PathBuf>, Vec<PathBuf>), WatchError> {
        // Reload the stack, exactly as startup loads it. Blocking file I/O,
        // TOML parse, deserialization, env pass, and (since the defaults
        // layer) a registry lock acquisition run off the tokio worker.
        let explicit = self.explicit.clone();
        let include_user = self.include_user;
        let legacy_path = if self.stack_mode {
            None
        } else {
            self.settings_paths.first().cloned()
        };
        let reloaded = tokio::task::spawn_blocking(move || {
            if let Some(path) = legacy_path {
                Settings::load_from(&path).map_err(|e| format!("config reload failed: {e}"))
            } else {
                Settings::load_stack_with_provenance(explicit.as_deref(), include_user)
                    .map(|loaded| loaded.settings)
                    .map_err(|e| format!("config reload failed: {e}"))
            }
        })
        .await
        .map_err(|e| WatchError::ConfigError {
            reason: format!("config reload task failed: {e}"),
        })?
        .map_err(|reason| WatchError::ConfigError { reason })?;

        // An invalid reload is rejected, never half-applied: the committed
        // baseline is untouched, so the previous config stays in force and
        // the server survives.
        reloaded
            .validate()
            .map_err(|reason| WatchError::ConfigError {
                reason: format!("reloaded config invalid: {reason}"),
            })?;

        let new_paths: HashSet<PathBuf> = reloaded.indexing.indexed_paths.into_iter().collect();

        let last_paths = self.last_indexed_paths.read().await;

        // Compute added and removed against the committed baseline.
        let added: Vec<PathBuf> = new_paths.difference(&last_paths).cloned().collect();
        let removed: Vec<PathBuf> = last_paths.difference(&new_paths).cloned().collect();

        Ok((added, removed))
    }
}

#[async_trait]
impl WatchHandler for ConfigFileHandler {
    fn name(&self) -> &str {
        "config"
    }

    fn matches(&self, path: &Path) -> bool {
        let canonical_event = Self::canonical_or_raw(path);
        if self.canonical_layers().contains(&canonical_event) {
            return true;
        }
        // Vanished files have no canonical form; compare raw paths so
        // deletion events still match their layer.
        self.current_layer_paths().iter().any(|p| path == *p)
    }

    async fn tracked_paths(&self) -> Vec<PathBuf> {
        // Track every existing layer file.
        self.current_layer_paths()
            .into_iter()
            .filter(|p| p.exists())
            .collect()
    }

    /// Parent directories of both layer paths, unconditionally: a layer
    /// created after startup is observed through its parent. For a
    /// symlinked layer, watch the link and the canonical target's parent.
    /// When the project layer is not discoverable, watch the working
    /// directory itself: that is where `init` will create it and where
    /// discovery starts.
    async fn watch_roots(&self) -> Vec<PathBuf> {
        let mut roots = Vec::new();
        for layer in self.current_layer_paths() {
            if let Some(parent) = layer.parent()
                && !parent.as_os_str().is_empty()
                && !roots.contains(&parent.to_path_buf())
            {
                roots.push(parent.to_path_buf());
            }
            // Dotfiles-style symlinked layer: the target lives elsewhere.
            if let Ok(canonical) = std::fs::canonicalize(&layer)
                && canonical != layer
                && let Some(parent) = canonical.parent()
                && !roots.contains(&parent.to_path_buf())
            {
                roots.push(parent.to_path_buf());
            }
        }
        if self.stack_mode && self.explicit.is_none() && Settings::find_workspace_config().is_none()
        {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            if !roots.contains(&cwd) {
                roots.push(cwd);
            }
        }
        roots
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
        // A deleted layer is a diff like any other: recompute against the
        // committed baseline and reload (usually to defaults) instead of
        // keeping the stale effective paths forever. An explicit `--config`
        // that vanished errors in the loader, which surfaces as a config
        // error with the previous config retained.
        let (added, removed) = self.compute_diff().await?;

        Ok(WatchAction::ReloadConfig { added, removed })
    }

    /// Advance the committed baseline after the reload lane applies it.
    async fn note_reload_applied(&self, added: &[PathBuf], removed: &[PathBuf]) {
        let mut baseline = self.last_indexed_paths.write().await;
        for path in removed {
            baseline.remove(path);
        }
        for path in added {
            baseline.insert(path.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_layer(dir: &std::path::Path, indexed: &[&str]) -> PathBuf {
        let path = dir.join("settings.toml");
        let mut body = String::from("[indexing]\nindexed_paths = [");
        for (i, root) in indexed.iter().enumerate() {
            if i > 0 {
                body.push_str(", ");
            }
            body.push_str(&format!("\"{root}\""));
        }
        body.push_str("]\n");
        std::fs::write(&path, body).unwrap();
        path
    }

    #[tokio::test]
    async fn diff_is_read_only_until_the_lane_commits() {
        let dir = tempfile::tempdir().unwrap();
        let root_a = dir.path().join("a");
        std::fs::create_dir_all(&root_a).unwrap();
        let root_b = dir.path().join("b");
        std::fs::create_dir_all(&root_b).unwrap();
        write_layer(dir.path(), &[root_a.to_str().unwrap()]);
        let layer = dir.path().join("settings.toml");
        let handler = ConfigFileHandler::new(layer.clone()).unwrap();

        // No changes: empty diff.
        let (added, removed) = handler.compute_diff().await.unwrap();
        assert!(added.is_empty() && removed.is_empty());

        // Add a root to the file: the diff reports it but the baseline
        // stays put until the lane commits (contention retry reads the
        // same diff twice).
        std::fs::write(
            &layer,
            format!(
                "[indexing]\nindexed_paths = [\"{}\", \"{}\"]\n",
                root_a.display(),
                root_b.display()
            ),
        )
        .unwrap();
        let (added, _) = handler.compute_diff().await.unwrap();
        assert_eq!(added, vec![root_b.clone()]);
        // Still uncommitted: the same diff reports again.
        let (added_again, _) = handler.compute_diff().await.unwrap();
        assert_eq!(added_again, vec![root_b.clone()]);
        handler
            .note_reload_applied(std::slice::from_ref(&root_b), &[])
            .await;
        let (added_after, removed_after) = handler.compute_diff().await.unwrap();
        assert!(added_after.is_empty() && removed_after.is_empty());
    }

    #[tokio::test]
    async fn delete_layer_reloads_to_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let root_a = dir.path().join("a");
        std::fs::create_dir_all(&root_a).unwrap();
        let layer = write_layer(dir.path(), &[root_a.to_str().unwrap()]);
        let handler = ConfigFileHandler::new(layer.clone()).unwrap();
        std::fs::remove_file(&layer).unwrap();

        match handler.on_delete(&layer).await.unwrap() {
            WatchAction::ReloadConfig { added, removed } => {
                assert!(added.is_empty());
                assert_eq!(removed, vec![root_a]);
            }
            other => panic!("deletion must reload, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn invalid_layer_is_rejected_with_previous_config_retained() {
        let dir = tempfile::tempdir().unwrap();
        let root_a = dir.path().join("a");
        std::fs::create_dir_all(&root_a).unwrap();
        let layer = write_layer(dir.path(), &[root_a.to_str().unwrap()]);
        let handler = ConfigFileHandler::new(layer.clone()).unwrap();
        std::fs::write(&layer, "[indexing\nbroken toml = = =\n").unwrap();

        let err = handler
            .compute_diff()
            .await
            .expect_err("invalid TOML must fail");
        assert!(
            err.to_string().contains("config reload failed"),
            "rejection names the reload: {err}"
        );
        // Baseline untouched: fixing the file diffs cleanly afterwards.
        write_layer(dir.path(), &[root_a.to_str().unwrap()]);
        let (added, removed) = handler.compute_diff().await.unwrap();
        assert!(added.is_empty() && removed.is_empty());
    }

    #[test]
    fn matches_canonicalizes_both_sides() {
        let dir = tempfile::tempdir().unwrap();
        let layer = write_layer(dir.path(), &[]);
        let handler = ConfigFileHandler::new(layer.clone()).unwrap();
        // Canonical event matches a raw layer path and vice versa.
        let canonical = layer.canonicalize().unwrap();
        assert!(handler.matches(&canonical));
        assert!(handler.matches(&layer));
        assert!(!handler.matches(dir.path()));
        // A vanished path still matches by raw form (deletion events).
        let gone = dir.path().join("gone.toml");
        assert!(!handler.matches(&gone));
    }
}
