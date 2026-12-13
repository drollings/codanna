//! Indexed-path management: the indexed_paths list and its canonicalized cache.

use super::Settings;
use std::path::{Path, PathBuf};

impl Settings {
    /// The cache is the comparison surface (strip-base selection tests
    /// canonicalized file paths against it); hand-edited or legacy entries
    /// may carry symlink components, so canonicalize here. The serialized
    /// `indexing.indexed_paths` stays verbatim to round-trip the user's file.
    pub(super) fn sync_indexed_path_cache(&mut self) {
        self.indexed_paths_cache = self
            .indexing
            .indexed_paths
            .iter()
            .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
            .collect();
    }

    /// Add a folder to the list of indexed paths
    pub fn add_indexed_path(&mut self, path: PathBuf) -> Result<(), String> {
        // Canonicalize the path to avoid duplicates
        let canonical_path = path
            .canonicalize()
            .map_err(|e| format!("Invalid path: {e}"))?;

        // Track whether we should remove child paths that are covered by the new entry
        let mut has_descendants = false;

        // Check if path already exists or is covered by an existing parent
        for existing in &self.indexed_paths_cache {
            if *existing == canonical_path {
                return Err(format!("Path already indexed: {}", path.display()));
            }

            // If an existing entry is an ancestor of the new path, treat as already indexed
            if canonical_path.starts_with(existing) {
                return Err(format!(
                    "Path already indexed: {} (covered by {})",
                    path.display(),
                    crate::parsing::paths::render_absolute_path(existing).display()
                ));
            }

            // Record descendant paths so we can prune them before inserting the parent
            if existing.starts_with(&canonical_path) {
                has_descendants = true;
            }
        }

        if has_descendants {
            // Remove any paths that are descendants of the new canonical path
            self.indexing
                .indexed_paths
                .retain(|existing| !existing.starts_with(&canonical_path));
            self.indexed_paths_cache
                .retain(|existing| !existing.starts_with(&canonical_path));
        }

        // Add the path
        self.indexing.indexed_paths.push(canonical_path.clone());
        self.indexed_paths_cache.push(canonical_path);
        Ok(())
    }

    /// Remove a folder from the list of indexed paths
    pub fn remove_indexed_path(&mut self, path: &Path) -> Result<(), String> {
        // A removed-then-deleted root (`remove-dir` + `rm -rf`) no longer
        // canonicalizes; fall back to a lexical normalize rather than
        // downgrading the whole removal to a warning with a stale root.
        let canonical_path = path
            .canonicalize()
            .unwrap_or_else(|_| lexical_normalize(path));

        let original_len = self.indexing.indexed_paths.len();
        self.indexing.indexed_paths.retain(|p| p != &canonical_path);
        self.indexed_paths_cache.retain(|p| p != &canonical_path);

        if self.indexing.indexed_paths.len() == original_len {
            return Err(format!(
                "Path not found in indexed paths: {}",
                path.display()
            ));
        }

        Ok(())
    }

    /// Get all indexed paths
    /// Returns empty vector if none are configured (maintains backward compatibility)
    pub fn get_indexed_paths(&self) -> Vec<PathBuf> {
        self.indexing.indexed_paths.clone()
    }
}

/// Lexically normalize a path without touching the filesystem: absolutize
/// against the current directory, then resolve `.` and `..` components.
/// Used when a path no longer exists on disk (removed roots) and
/// `canonicalize` cannot run.
pub(crate) fn lexical_normalize(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            std::path::Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            std::path::Component::RootDir => normalized.push(component.as_os_str()),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            std::path::Component::Normal(part) => normalized.push(part),
        }
    }
    if normalized.as_os_str().is_empty() {
        PathBuf::from("/")
    } else {
        normalized
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_normalize_resolves_dots_without_io() {
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(lexical_normalize(Path::new("a/./b/../c")), cwd.join("a/c"));
        assert_eq!(lexical_normalize(&cwd.join("x/../y")), cwd.join("y"));
    }

    #[test]
    fn remove_missing_root_still_removes() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("gone");
        std::fs::create_dir_all(&root).unwrap();
        let mut settings = crate::config::Settings {
            index_path: dir.path().join("index"),
            workspace_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        settings.add_indexed_path(root.clone()).unwrap();
        assert_eq!(settings.indexing.indexed_paths.len(), 1);
        // The `remove-dir` + `rm -rf` workflow: the directory is gone, but
        // the removal must still succeed instead of erroring out.
        std::fs::remove_dir_all(&root).unwrap();
        assert!(root.canonicalize().is_err());
        settings.remove_indexed_path(&root).unwrap();
        assert!(settings.indexing.indexed_paths.is_empty());
        assert!(settings.indexed_paths_cache.is_empty());
    }
}
