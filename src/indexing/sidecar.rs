//! Mirrored sidecar layout: the single path-mapping and persistence
//! owner for file purpose sidecars.
//!
//! Layout is sparse and file-for-file: a workspace-relative source file
//! `./src/a/b.rs` mirrors to `<index_path>/src/a/b.rs.purpose.json`.
//! Only explicit indexing/maintenance paths write or delete; serving
//! (`explain`, MCP reads) opens existing records read-only. Directory
//! and crate purpose records are derived/indexed metadata documents,
//! never file sidecars.

use crate::purpose::{PURPOSE_SCHEMA_VERSION, PurposeRecord, PurposeSubject};
use std::path::{Component, Path, PathBuf};

/// Suffix appended to the mirrored source file name.
pub const SIDECAR_SUFFIX: &str = ".purpose.json";

/// Sidecar path/persistence failures (loud, never silent).
#[derive(Debug)]
pub enum SidecarError {
    /// Source path is not a safe workspace-relative file path.
    InvalidPath(String),
    /// Source path collides with reserved index artifacts.
    ReservedPath(String),
    /// Resolved path escapes the workspace or index root (symlink).
    EscapesRoot(String),
    /// Directory/crate records never become file sidecars.
    NotAFileSubject(String),
    /// Record subject does not match the mirrored source path.
    SubjectMismatch(String),
    /// Sidecar payload is malformed or an unsupported version.
    InvalidRecord(String),
    /// Filesystem failure.
    Io(std::io::Error),
}

impl std::fmt::Display for SidecarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidPath(msg) => write!(f, "sidecar path invalid: {msg}"),
            Self::ReservedPath(msg) => write!(f, "sidecar path reserved: {msg}"),
            Self::EscapesRoot(msg) => write!(f, "sidecar path escapes its root: {msg}"),
            Self::NotAFileSubject(msg) => write!(f, "sidecar refused: {msg}"),
            Self::SubjectMismatch(msg) => write!(f, "sidecar subject mismatch: {msg}"),
            Self::InvalidRecord(msg) => write!(f, "sidecar record invalid: {msg}"),
            Self::Io(error) => write!(f, "sidecar io: {error}"),
        }
    }
}

impl std::error::Error for SidecarError {}

impl From<std::io::Error> for SidecarError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// Sidecar operation result.
pub type SidecarResult<T> = Result<T, SidecarError>;

/// Reserved file names owned by the index itself (never mirrored).
const RESERVED_FILE_NAMES: &[&str] = &["meta.json", "freshness.json"];
/// Reserved suffixes owned by serving state.
const RESERVED_INDEX_ACTIVITY: &str = "indexing.lock";

/// Sparse mirrored layout: workspace-relative sources under the index.
#[derive(Debug, Clone)]
pub struct MirroredSidecarLayout {
    workspace_root: PathBuf,
    index_path: PathBuf,
}

impl MirroredSidecarLayout {
    /// Build over a workspace root and its index directory.
    #[must_use]
    pub fn new(workspace_root: impl Into<PathBuf>, index_path: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            index_path: index_path.into(),
        }
    }

    /// Workspace root this layout mirrors from.
    #[must_use]
    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    /// Index directory sidecars mirror into.
    #[must_use]
    pub fn index_path(&self) -> &Path {
        &self.index_path
    }

    /// Validate a workspace-relative source path and return its normal
    /// components. Absolute paths, parent traversal, empty paths, the
    /// workspace root itself, and index-owned names are refused.
    fn validate_source(source_rel: &Path) -> SidecarResult<Vec<std::ffi::OsString>> {
        if source_rel.is_absolute() {
            return Err(SidecarError::InvalidPath(format!(
                "{} is absolute; sources mirror workspace-relative paths",
                source_rel.display()
            )));
        }
        let mut components: Vec<std::ffi::OsString> = Vec::new();
        for component in source_rel.components() {
            match component {
                Component::Normal(part) => components.push(part.to_os_string()),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(SidecarError::InvalidPath(format!(
                        "{} escapes the workspace root",
                        source_rel.display()
                    )));
                }
            }
        }
        if components.is_empty() {
            return Err(SidecarError::InvalidPath(
                "empty source path names no file".to_string(),
            ));
        }
        let local_dir = crate::init::local_dir_name();
        if components
            .first()
            .is_some_and(|first| first.to_string_lossy() == local_dir)
        {
            return Err(SidecarError::ReservedPath(format!(
                "{} lives inside the index directory itself",
                source_rel.display()
            )));
        }
        let file_name = components
            .last()
            .map(|part| part.to_string_lossy().into_owned())
            .unwrap_or_default();
        if RESERVED_FILE_NAMES.contains(&file_name.as_str())
            || file_name == RESERVED_INDEX_ACTIVITY
            || file_name.ends_with(SIDECAR_SUFFIX)
        {
            return Err(SidecarError::ReservedPath(format!(
                "{} collides with index-owned artifacts",
                source_rel.display()
            )));
        }
        Ok(components)
    }

    /// Mirrored sidecar path for a workspace-relative source file:
    /// `<index_path>/src/a/b.rs` becomes
    /// `<index_path>/src/a/b.rs.purpose.json`.
    pub fn sidecar_path(&self, source_rel: &Path) -> SidecarResult<PathBuf> {
        let components = Self::validate_source(source_rel)?;
        let mut path = self.index_path.clone();
        for component in &components {
            path.push(component);
        }
        let mirrored = format!(
            "{}{}",
            path.file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
            SIDECAR_SUFFIX
        );
        path.set_file_name(mirrored);
        if !path.starts_with(&self.index_path) {
            return Err(SidecarError::EscapesRoot(format!(
                "{} escapes the index directory",
                path.display()
            )));
        }
        Ok(path)
    }

    /// Reverse mapping: sidecar path back to its source-relative path.
    #[must_use]
    pub fn source_rel_for_sidecar(&self, sidecar: &Path) -> Option<PathBuf> {
        let rel = sidecar.strip_prefix(&self.index_path).ok()?;
        let file_name = rel.file_name()?.to_string_lossy();
        let source_name = file_name.strip_suffix(SIDECAR_SUFFIX)?;
        let mut source = rel.to_path_buf();
        source.set_file_name(source_name);
        Self::validate_source(&source).ok()?;
        Some(source)
    }

    /// Symlink containment for an existing (or ancestor-existing) path:
    /// canonicalized ancestors must stay under the canonical index root.
    fn check_containment(&self, path: &Path) -> SidecarResult<()> {
        let canonical_index = self
            .index_path
            .canonicalize()
            .unwrap_or_else(|_| self.index_path.clone());
        let mut probe = path.to_path_buf();
        loop {
            if probe.exists() {
                let canonical = probe.canonicalize()?;
                if !canonical.starts_with(&canonical_index) && canonical != canonical_index {
                    return Err(SidecarError::EscapesRoot(format!(
                        "{} resolves outside the index directory",
                        path.display()
                    )));
                }
                return Ok(());
            }
            match probe.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => probe = parent.to_path_buf(),
                _ => return Ok(()),
            }
        }
    }
}

/// Read/write/delete primitives for mirrored file sidecars.
///
/// Writes are atomic (temp file plus rename via the shared writer) and
/// sparse: directories are created only along written files and pruned
/// when they empty. Callers on serving paths must use `read` only.
#[derive(Debug, Clone)]
pub struct SidecarStore {
    layout: MirroredSidecarLayout,
}

impl SidecarStore {
    /// Build over a workspace root and index directory.
    #[must_use]
    pub fn new(workspace_root: impl Into<PathBuf>, index_path: impl Into<PathBuf>) -> Self {
        Self {
            layout: MirroredSidecarLayout::new(workspace_root, index_path),
        }
    }

    /// Layout this store mirrors through.
    #[must_use]
    pub fn layout(&self) -> &MirroredSidecarLayout {
        &self.layout
    }

    /// Create or replace a reviewed note keyed to the current source bytes.
    pub fn annotate(&self, source: &Path, purpose: &str) -> SidecarResult<PathBuf> {
        let root = self.layout.workspace_root().canonicalize()?;
        let full = root.join(source).canonicalize()?;
        let relative = full.strip_prefix(&root).map_err(|_| {
            SidecarError::EscapesRoot(format!("{} is outside the workspace", source.display()))
        })?;
        let purpose = purpose.trim();
        if purpose.is_empty() || !full.is_file() {
            return Err(SidecarError::InvalidRecord(
                "a source file and non-empty purpose are required".into(),
            ));
        }
        let body = std::fs::read_to_string(full.as_path())?;
        let record = PurposeRecord::new(
            PurposeSubject::File(relative.to_path_buf()),
            purpose,
            crate::purpose::PurposeOrigin::ReviewAnnotated,
            crate::purpose::PurposeReviewState::Reviewed,
            crate::purpose::source_hash_for_text(&body),
        );
        self.write(relative, &record)
    }

    /// Discover mirrored files independently of their index records, so a
    /// failed cleanup can be retried by the next sync.
    pub(crate) fn mirrored_sources(&self) -> impl Iterator<Item = SidecarResult<PathBuf>> + '_ {
        walkdir::WalkDir::new(self.layout.index_path())
            .follow_links(false)
            .sort_by_file_name()
            .into_iter()
            .filter_map(|entry| match entry {
                Ok(entry) if !entry.file_type().is_dir() => {
                    self.layout.source_rel_for_sidecar(entry.path()).map(Ok)
                }
                Ok(_) => None,
                Err(error) => Some(Err(std::io::Error::from(error).into())),
            })
    }

    /// Write one file purpose record atomically. Directory/crate
    /// subjects and subject/path mismatches are refused.
    pub fn write(&self, source_rel: &Path, record: &PurposeRecord) -> SidecarResult<PathBuf> {
        let PurposeSubject::File(subject_path) = &record.subject else {
            return Err(SidecarError::NotAFileSubject(format!(
                "{} is not a file subject; directory/crate purpose never becomes a sidecar",
                record.subject.key()
            )));
        };
        let subject_rel = PathBuf::from(subject_path.to_string_lossy().replace('\\', "/"));
        if subject_rel != source_rel {
            return Err(SidecarError::SubjectMismatch(format!(
                "record subject {} does not match mirrored source {}",
                subject_rel.display(),
                source_rel.display()
            )));
        }
        let path = self.layout.sidecar_path(source_rel)?;
        self.layout.check_containment(&path)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        self.layout.check_containment(&path)?;
        let mut bytes = serde_json::to_vec_pretty(record)
            .map_err(|error| SidecarError::InvalidRecord(error.to_string()))?;
        bytes.push(b'\n');
        common_core::io::write_atomic(&path, &bytes)?;
        Ok(path)
    }

    /// Read one mirrored record; missing sidecars read as `None`.
    /// Malformed payloads and unsupported versions fail loudly.
    pub fn read(&self, source_rel: &Path) -> SidecarResult<Option<PurposeRecord>> {
        let path = self.layout.sidecar_path(source_rel)?;
        if !path.exists() {
            return Ok(None);
        }
        self.layout.check_containment(&path)?;
        let bytes = std::fs::read(&path)?;
        let text = String::from_utf8(bytes)
            .map_err(|error| SidecarError::InvalidRecord(error.to_string()))?;
        let record: PurposeRecord = serde_json::from_str(&text)
            .map_err(|error| SidecarError::InvalidRecord(error.to_string()))?;
        if record.version != PURPOSE_SCHEMA_VERSION {
            return Err(SidecarError::InvalidRecord(format!(
                "{} carries purpose schema {}, this build reads {}",
                path.display(),
                record.version,
                PURPOSE_SCHEMA_VERSION
            )));
        }
        Ok(Some(record))
    }

    /// Delete one mirrored sidecar and prune emptied mirror directories
    /// back toward (never including) the index root.
    pub fn delete(&self, source_rel: &Path) -> SidecarResult<bool> {
        let path = self.layout.sidecar_path(source_rel)?;
        if !path.exists() {
            return Ok(false);
        }
        self.layout.check_containment(&path)?;
        std::fs::remove_file(&path)?;
        if let Some(parent) = path.parent() {
            self.prune_empty_dirs(parent)?;
        }
        Ok(true)
    }

    /// Remove empty directories from `start` upward, stopping at the
    /// index root. Non-empty directories stop the climb silently.
    pub fn prune_empty_dirs(&self, start: &Path) -> SidecarResult<()> {
        let mut current = start.to_path_buf();
        while current.starts_with(self.layout.index_path()) && current != self.layout.index_path {
            match std::fs::remove_dir(&current) {
                Ok(()) => match current.parent() {
                    Some(parent) => current = parent.to_path_buf(),
                    None => break,
                },
                Err(_) => break,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::purpose::{PurposeOrigin, PurposeReviewState};

    fn record_for(source: &str) -> PurposeRecord {
        PurposeRecord::new(
            PurposeSubject::File(PathBuf::from(source)),
            "Runs one bounded step",
            PurposeOrigin::CommentDerived,
            PurposeReviewState::Unreviewed,
            "hash",
        )
    }

    fn store() -> (tempfile::TempDir, SidecarStore) {
        let dir = tempfile::tempdir().expect("tempdir");
        let workspace = dir.path().join("ws");
        let index = dir.path().join("ws/.codanna/index");
        std::fs::create_dir_all(&index).expect("index dir");
        (dir, SidecarStore::new(workspace, index))
    }

    #[test]
    fn mirror_mapping_is_sparse_and_reversible() {
        let (_dir, store) = store();
        let layout = store.layout();
        let sidecar = layout
            .sidecar_path(Path::new("src/a/b.rs"))
            .expect("mirrors");
        assert!(sidecar.ends_with("src/a/b.rs.purpose.json"), "{sidecar:?}");
        assert_eq!(
            layout.source_rel_for_sidecar(&sidecar),
            Some(PathBuf::from("src/a/b.rs"))
        );
        let root_level = layout.sidecar_path(Path::new("lib.rs")).expect("mirrors");
        assert!(root_level.ends_with("lib.rs.purpose.json"));
    }

    #[test]
    fn traversal_absolute_and_reserved_paths_are_refused() {
        let (_dir, store) = store();
        let layout = store.layout();
        let local_index_source = format!("{}/index/src/a.rs", crate::init::local_dir_name());
        for bad in [
            "../escape.rs",
            "src/../../escape.rs",
            "/absolute.rs",
            local_index_source.as_str(),
            "meta.json",
            "src/freshness.json",
            "src/a.rs.purpose.json",
            "",
            ".",
        ] {
            assert!(
                layout.sidecar_path(Path::new(bad)).is_err(),
                "path {bad:?} must be refused"
            );
        }
    }

    #[test]
    fn write_read_delete_round_trips_atomically() {
        let (_dir, store) = store();
        let record = record_for("src/a/b.rs");
        let path = store
            .write(Path::new("src/a/b.rs"), &record)
            .expect("writes");
        assert!(path.is_file());
        assert_eq!(
            store.read(Path::new("src/a/b.rs")).expect("reads"),
            Some(record)
        );
        assert_eq!(
            store.read(Path::new("src/missing.rs")).expect("missing"),
            None
        );
        assert!(store.delete(Path::new("src/a/b.rs")).expect("deletes"));
        assert!(
            !store
                .delete(Path::new("src/a/b.rs"))
                .expect("second delete")
        );
        assert!(!path.exists());
        // Sparse pruning removed the emptied mirror chain.
        assert!(!path.parent().expect("parent").exists());
    }

    #[test]
    fn directory_and_crate_records_never_become_sidecars() {
        let (_dir, store) = store();
        for subject in [
            PurposeSubject::Directory(PathBuf::from("src")),
            PurposeSubject::Crate(PathBuf::from("crates/engine")),
        ] {
            let record = PurposeRecord::new(
                subject,
                "text",
                PurposeOrigin::ReviewAnnotated,
                PurposeReviewState::Reviewed,
                "h",
            );
            assert!(
                matches!(
                    store.write(Path::new("src"), &record),
                    Err(SidecarError::NotAFileSubject(_))
                ),
                "non-file subjects must be refused"
            );
        }
    }

    #[test]
    fn subject_mismatch_is_refused() {
        let (_dir, store) = store();
        let record = record_for("src/other.rs");
        assert!(matches!(
            store.write(Path::new("src/a.rs"), &record),
            Err(SidecarError::SubjectMismatch(_))
        ));
    }

    #[test]
    fn symlink_escape_is_refused_on_write() {
        let (dir, store) = store();
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).expect("outside dir");
        let parent = store
            .layout()
            .sidecar_path(Path::new("src/a.rs"))
            .expect("mirrors")
            .parent()
            .expect("parent")
            .to_path_buf();
        std::fs::create_dir_all(parent.parent().expect("grandparent")).expect("mirror parent");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, &parent).expect("symlink");
        #[cfg(unix)]
        {
            let record = record_for("src/a.rs");
            assert!(
                matches!(
                    store.write(Path::new("src/a.rs"), &record),
                    Err(SidecarError::EscapesRoot(_))
                ),
                "symlinked mirror escaping the index must be refused"
            );
        }
    }
}
