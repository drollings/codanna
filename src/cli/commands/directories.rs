//! Directory management commands (add-dir, remove-dir, list-dirs).

use std::path::{Path, PathBuf};

use crate::config::Settings;

/// Reason why a path was skipped during add operation.
#[derive(Debug)]
pub enum SkipReason {
    /// Path is covered by an existing indexed parent directory.
    CoveredBy(PathBuf),
    /// Path is already present in indexed paths.
    AlreadyPresent,
    /// Path is a file (files are indexed but not persisted to settings).
    FileNotPersisted,
}

/// Represents a path that was skipped during add operation.
#[derive(Debug)]
pub struct SkippedPath {
    pub path: PathBuf,
    pub reason: SkipReason,
}

/// Add paths to the project layer, returning the reloaded effective settings
/// plus added/skipped reports.
///
/// The edit touches only `indexing.indexed_paths` in the raw project-layer
/// document (comments and every other key survive); user-tier values are
/// never baked into project files. `include_user` mirrors `--no-user-config`
/// for the in-memory reload — the file edit itself is user-independent.
///
/// For `add-dir` (strict=true): Returns error if path already exists.
/// For `index` (strict=false): Silently skips existing paths (idempotent).
pub fn add_paths_to_settings(
    paths: &[PathBuf],
    config_path: &Path,
    strict: bool,
    include_user: bool,
) -> Result<(Settings, Vec<PathBuf>, Vec<SkippedPath>), String> {
    // Files index ad-hoc: they never persist (unchanged single-home rule).
    let mut added_paths = Vec::new();
    let mut skipped_paths = Vec::new();
    let mut dirs: Vec<PathBuf> = Vec::new();
    for path in paths {
        if path.is_file() {
            if strict {
                return Err(format!(
                    "Path must be a directory (got file): {}",
                    path.display()
                ));
            }
            skipped_paths.push(SkippedPath {
                path: path.clone(),
                reason: SkipReason::FileNotPersisted,
            });
        } else {
            dirs.push(path.clone());
        }
    }

    // Sparse edit so user-tier values are never baked into project files.
    // Non-strict (`index`) is per-path idempotent: one duplicate never
    // forfeits the rest of the batch. Strict (`add-dir` internals) is atomic.
    if strict {
        let added = crate::config::layered::add_indexed_paths_to_project_layer(config_path, &dirs)?;
        added_paths.extend(added);
    } else {
        let mut pending_skip: Vec<PathBuf> = Vec::new();
        for dir in &dirs {
            match crate::config::layered::add_indexed_paths_to_project_layer(
                config_path,
                std::slice::from_ref(dir),
            ) {
                Ok(mut added) => added_paths.append(&mut added),
                Err(e) if e.contains("already indexed") => pending_skip.push(dir.clone()),
                Err(e) => return Err(e),
            }
        }
        if !pending_skip.is_empty() {
            let probe = reload_after_edit(config_path, include_user)?;
            for path in pending_skip {
                skipped_paths.push(SkippedPath {
                    path: path.clone(),
                    reason: coverage_reason(&path, &probe),
                });
            }
        }
    }

    let settings = reload_after_edit(config_path, include_user)?;
    Ok((settings, added_paths, skipped_paths))
}

/// Reload the effective stack after a project-layer edit.
fn reload_after_edit(config_path: &Path, include_user: bool) -> Result<Settings, String> {
    // The edited file occupies the project slot.
    let explicit = Some(config_path);
    Settings::load_stack_with_provenance(explicit, include_user)
        .map(|loaded| loaded.settings)
        .map_err(|e| format!("Error loading configuration: {e}"))
}

/// Classify why an idempotent add skipped a path, against effective settings.
fn coverage_reason(path: &Path, settings: &Settings) -> SkipReason {
    let canonical = path.canonicalize().ok();
    match canonical {
        Some(canonical) => settings
            .indexing
            .indexed_paths
            .iter()
            .find(|existing| canonical.starts_with(existing.as_path()))
            .map(|existing| {
                if canonical == *existing {
                    SkipReason::AlreadyPresent
                } else {
                    SkipReason::CoveredBy(existing.clone())
                }
            })
            .unwrap_or(SkipReason::AlreadyPresent),
        None => SkipReason::AlreadyPresent,
    }
}

/// Run add-dir command.
pub fn run_add_dir(path: PathBuf, cli_config: Option<&Path>, include_user: bool) {
    let config_path = resolve_config_path(cli_config);

    match add_paths_to_settings(
        std::slice::from_ref(&path),
        &config_path,
        false,
        include_user,
    ) {
        Ok((settings, added_paths, skipped_paths)) => {
            if !added_paths.is_empty() {
                println!("Added directory to indexed paths: {}", path.display());
                println!("Configuration saved to: {}", config_path.display());
            } else if !skipped_paths.is_empty() {
                println!("Directory already in indexed paths: {}", path.display());
            }
            println!("\nCurrent indexed paths:");
            for indexed_path in &settings.indexing.indexed_paths {
                println!(
                    "  - {}",
                    crate::parsing::paths::render_absolute_path(indexed_path).display()
                );
            }
        }
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    }
}

/// Run remove-dir command.
pub fn run_remove_dir(path: PathBuf, cli_config: Option<&Path>, include_user: bool) {
    let config_path = resolve_config_path(cli_config);

    match crate::config::layered::remove_indexed_path_from_project_layer(&config_path, &path) {
        Ok(()) => {
            println!("Removed directory from indexed paths: {}", path.display());
            println!("Configuration saved to: {}", config_path.display());

            // Show the remaining effective paths (user layer carries none).
            match Settings::load_stack_with_provenance(Some(&config_path), include_user) {
                Ok(loaded) if loaded.settings.indexing.indexed_paths.is_empty() => {
                    println!("\nNo indexed paths configured.");
                }
                Ok(loaded) => {
                    println!("\nRemaining indexed paths:");
                    for indexed_path in &loaded.settings.indexing.indexed_paths {
                        println!(
                            "  - {}",
                            crate::parsing::paths::render_absolute_path(indexed_path).display()
                        );
                    }
                }
                Err(e) => {
                    eprintln!("Error loading configuration: {e}");
                    std::process::exit(1);
                }
            }
        }
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    }
}

/// Run list-dirs command.
pub fn run_list_dirs(config: &Settings) {
    println!("Indexed directories:");
    if config.indexing.indexed_paths.is_empty() {
        println!("  (none configured)");
        println!("\nTo add directories: codanna add-dir <path>");
    } else {
        for path in &config.indexing.indexed_paths {
            println!(
                "  - {}",
                crate::parsing::paths::render_absolute_path(path).display()
            );
        }
    }
}

fn resolve_config_path(cli_config: Option<&Path>) -> PathBuf {
    if let Some(custom_path) = cli_config {
        custom_path.to_path_buf()
    } else {
        crate::config::layered::resolve_project_file_for_write(None).unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1);
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn test_add_paths_to_settings_records_skipped_paths() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("settings.toml");
        let parent = temp_dir.path().join("parent");
        let child = parent.join("child");
        fs::create_dir_all(&child).unwrap();

        std::fs::write(&config_path, "[indexing]\nindexed_paths = []\n").unwrap();

        // Add parent to config
        let (settings, added, skipped) =
            add_paths_to_settings(std::slice::from_ref(&parent), &config_path, false, false)
                .expect("parent addition should succeed");
        assert_eq!(added.len(), 1);
        assert!(skipped.is_empty());
        assert!(
            settings
                .indexing
                .indexed_paths
                .iter()
                .any(|p| p == &parent.canonicalize().unwrap()),
            "reloaded effective settings carry the parent"
        );

        // Attempt to add child - should be skipped and report parent coverage
        let (_, added_again, skipped_paths) =
            add_paths_to_settings(std::slice::from_ref(&child), &config_path, false, false)
                .expect("child addition should be skipped gracefully");
        assert!(added_again.is_empty(), "child path should not be added");
        assert_eq!(skipped_paths.len(), 1);
        let skipped = &skipped_paths[0];
        assert_eq!(skipped.path, child);
        let parent_canonical = parent.canonicalize().unwrap();
        match &skipped.reason {
            SkipReason::CoveredBy(p) => assert_eq!(
                p, &parent_canonical,
                "Expected skipped path to report coverage by parent"
            ),
            other => panic!("Unexpected skip reason: {other:?}"),
        }
    }

    #[test]
    fn test_add_paths_to_settings_skips_files_without_persisting() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("settings.toml");
        let file_path = temp_dir.path().join("single.rs");
        fs::write(&file_path, "fn main() {}\n").unwrap();

        std::fs::write(&config_path, "[indexing]\nindexed_paths = []\n").unwrap();

        let (settings, added, skipped) =
            add_paths_to_settings(std::slice::from_ref(&file_path), &config_path, false, false)
                .expect("file addition should succeed");
        assert!(added.is_empty(), "file should not be persisted in config");
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].path, file_path);
        assert!(matches!(skipped[0].reason, SkipReason::FileNotPersisted));

        let reloaded = Settings::load_from(&config_path).expect("config reload failed");
        assert!(
            reloaded.indexing.indexed_paths.is_empty(),
            "file path should not be stored in indexed_paths"
        );
        drop(settings); // ensure no unused warnings
    }
}
