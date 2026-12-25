use crate::Symbol;
use crate::indexing::calculate_hash;
use crate::storage::DocumentIndex;
use crate::types::SymbolId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub const RECEIPTS_FILE: &str = "freshness.json";
pub const RECEIPTS_VERSION: u32 = 1;
pub const SETTLE_QUANTUM_SECS: u64 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bucket {
    Added,
    Modified,
    Pending,
    Deleted,
    Unchanged,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct FileDiff {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub pending: Vec<String>,
    pub deleted: Vec<String>,
    pub unchanged: Vec<String>,
}

impl FileDiff {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty()
            && self.modified.is_empty()
            && self.pending.is_empty()
            && self.deleted.is_empty()
    }

    #[must_use]
    pub fn reprocess(&self) -> Vec<String> {
        // One deterministic lane: additions before modifications.
        let mut out = self.added.clone();
        out.extend(self.modified.iter().cloned());
        out.sort();
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolReceipt {
    pub name: String,
    pub interface_hash: String,
    pub doc_hash: String,
    pub content_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FileReceipt {
    mtime_ns: u64,
    size: u64,
    hash: String,
    #[serde(default)]
    symbols: Vec<SymbolReceipt>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ReceiptsFile {
    version: u32,
    generation: u64,
    files: BTreeMap<String, FileReceipt>,
}

#[derive(Debug)]
pub struct FreshnessError(pub String);

impl std::fmt::Display for FreshnessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "freshness: {}", self.0)
    }
}

impl std::error::Error for FreshnessError {}

pub enum StoreState {
    Clean(FreshnessStore),
    Dirty(String),
}

pub struct FreshnessStore {
    dir: PathBuf,
    generation: u64,
    files: BTreeMap<String, FileReceipt>,
}

#[must_use]
pub fn interface_hash(kind: &str, signature: Option<&str>) -> String {
    calculate_hash(&format!("{kind}|{}", signature.unwrap_or("")))
}

#[must_use]
pub fn doc_hash(doc: Option<&str>) -> String {
    calculate_hash(doc.unwrap_or(""))
}

#[must_use]
pub fn symbol_receipts(symbols: &[Symbol], content_hash: &str) -> Vec<SymbolReceipt> {
    let mut out: Vec<SymbolReceipt> = symbols
        .iter()
        .map(|s| SymbolReceipt {
            name: s.name.to_string(),
            interface_hash: interface_hash(&format!("{:?}", s.kind), s.signature.as_deref()),
            doc_hash: doc_hash(s.doc_comment.as_deref()),
            content_hash: content_hash.to_string(),
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

#[must_use]
pub fn interfaces_equal(old: &[SymbolReceipt], new: &[SymbolReceipt]) -> bool {
    // Bodies and docs may drift; the interface contract is name plus shape.
    if old.len() != new.len() {
        return false;
    }
    old.iter()
        .zip(new.iter())
        .all(|(a, b)| a.name == b.name && a.interface_hash == b.interface_hash)
}

pub fn retain_changed_docs<D: AsRef<str>, L>(
    candidates: &mut Vec<(SymbolId, D, L)>,
    known_docs: &HashMap<&str, &str>,
    live_names: &HashMap<SymbolId, &str>,
) {
    // Embeddings are a pure function of doc text: identical docs keep
    // their vectors, so only unknown or changed docs regenerate.
    candidates.retain(|(id, doc, _)| {
        let same = live_names
            .get(id)
            .and_then(|name| known_docs.get(*name))
            .is_some_and(|hash| **hash == doc_hash(Some(doc.as_ref())));
        !same
    });
}

#[must_use]
pub fn generation_mismatch(meta_generation: Option<u64>, store_generation: u64) -> bool {
    // A manifest stamped past the receipts means the receipt write was
    // lost; the pair is mixed and the incremental must not run on it.
    matches!(meta_generation, Some(stamped) if stamped > store_generation)
}

fn mtime_ns(meta: &std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

fn within_settle_quantum(meta: &std::fs::Metadata) -> bool {
    // Hot files may still be written; the next burst sees them settled.
    let Ok(modified) = meta.modified() else {
        return true;
    };
    match std::time::SystemTime::now().duration_since(modified) {
        Ok(age) => age.as_secs() < SETTLE_QUANTUM_SECS,
        // Skewed clocks read as settled; the content hash still decides.
        Err(_) => false,
    }
}

fn receipts_path(index_dir: &Path) -> PathBuf {
    index_dir.join(RECEIPTS_FILE)
}

impl FreshnessStore {
    #[must_use]
    pub fn open(index_dir: &Path, index_nonempty: bool) -> StoreState {
        let path = receipts_path(index_dir);
        let body = match std::fs::read_to_string(&path) {
            Ok(body) => body,
            Err(_) if !index_nonempty => {
                return StoreState::Clean(Self {
                    dir: index_dir.to_path_buf(),
                    generation: 0,
                    files: BTreeMap::new(),
                });
            }
            Err(e) => return StoreState::Dirty(format!("receipts unreadable: {e}")),
        };
        let parsed: ReceiptsFile = match serde_json::from_str(&body) {
            Ok(parsed) => parsed,
            Err(e) => return StoreState::Dirty(format!("receipts corrupt: {e}")),
        };
        if parsed.version != RECEIPTS_VERSION {
            return StoreState::Dirty(format!("receipts version {}", parsed.version));
        }
        StoreState::Clean(Self {
            dir: index_dir.to_path_buf(),
            generation: parsed.generation,
            files: parsed.files,
        })
    }

    #[must_use]
    pub fn open_for_write(index_dir: &Path) -> FreshnessStore {
        // Writes heal forward: a missing or torn store starts empty and
        // the commit recaptures the world, instead of refusing to record.
        match Self::open(index_dir, false) {
            StoreState::Clean(store) => store,
            StoreState::Dirty(_) => Self {
                dir: index_dir.to_path_buf(),
                generation: 0,
                files: BTreeMap::new(),
            },
        }
    }

    #[must_use]
    pub fn last_committed(index_dir: &Path) -> Option<u64> {
        let body = std::fs::read_to_string(receipts_path(index_dir)).ok()?;
        serde_json::from_str::<ReceiptsFile>(&body)
            .ok()
            .map(|r| r.generation)
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Stored file keys for dirty-set classification.
    #[must_use]
    pub fn keys(&self) -> Vec<String> {
        self.files.keys().cloned().collect()
    }

    pub fn classify(&self, root: &Path, key: &str) -> Result<Bucket, FreshnessError> {
        let receipt = self.files.get(key);
        let disk = root.join(key);
        let meta = match std::fs::metadata(&disk) {
            Ok(meta) => meta,
            Err(_) if receipt.is_some() => return Ok(Bucket::Deleted),
            Err(_) => return Ok(Bucket::Unchanged),
        };
        let Some(known) = receipt else {
            return Ok(Bucket::Added);
        };
        // Stat first: equal stature proves clean without a content read.
        if known.mtime_ns == mtime_ns(&meta) && known.size == meta.len() {
            return Ok(Bucket::Unchanged);
        }
        if within_settle_quantum(&meta) {
            return Ok(Bucket::Pending);
        }
        let content = std::fs::read_to_string(&disk)
            .map_err(|e| FreshnessError(format!("unreadable {key}: {e}")))?;
        if calculate_hash(&content) == known.hash {
            Ok(Bucket::Unchanged)
        } else {
            Ok(Bucket::Modified)
        }
    }

    pub fn classify_all(&self, root: &Path, keys: &[String]) -> Result<FileDiff, FreshnessError> {
        let mut diff = FileDiff::default();
        for key in keys {
            match self.classify(root, key)? {
                Bucket::Added => diff.added.push(key.clone()),
                Bucket::Modified => diff.modified.push(key.clone()),
                Bucket::Pending => diff.pending.push(key.clone()),
                Bucket::Deleted => diff.deleted.push(key.clone()),
                Bucket::Unchanged => diff.unchanged.push(key.clone()),
            }
        }
        Ok(diff)
    }

    pub fn record_file(&mut self, root: &Path, key: &str) -> Result<(), FreshnessError> {
        let disk = root.join(key);
        let meta = std::fs::metadata(&disk)
            .map_err(|e| FreshnessError(format!("unstatable {key}: {e}")))?;
        let content = std::fs::read_to_string(&disk)
            .map_err(|e| FreshnessError(format!("unreadable {key}: {e}")))?;
        // Prior symbol hashes survive until the caller replaces them, so a
        // file-level record never blanks interface evidence by itself.
        let symbols = self
            .files
            .get(key)
            .map(|r| r.symbols.clone())
            .unwrap_or_default();
        self.files.insert(
            key.to_string(),
            FileReceipt {
                mtime_ns: mtime_ns(&meta),
                size: meta.len(),
                hash: calculate_hash(&content),
                symbols,
            },
        );
        Ok(())
    }

    pub fn record_symbols(&mut self, key: &str, symbols: Vec<SymbolReceipt>) {
        // File-level state first; symbol evidence without it would gate on
        // stature that was never observed.
        if let Some(receipt) = self.files.get_mut(key) {
            receipt.symbols = symbols;
        }
    }

    #[must_use]
    pub fn file_symbols(&self, key: &str) -> Option<&[SymbolReceipt]> {
        self.files
            .get(key)
            .map(|receipt| receipt.symbols.as_slice())
    }

    /// Content hash recorded for one file key.
    #[must_use]
    pub fn file_hash(&self, key: &str) -> Option<&str> {
        self.files.get(key).map(|receipt| receipt.hash.as_str())
    }

    /// Read-only cached hash when the stored receipt still matches the
    /// live file stature (mtime/size); serving skips re-reading unchanged
    /// bytes and never writes receipts.
    #[must_use]
    pub fn cached_file_hash(&self, root: &Path, key: &str) -> Option<&str> {
        let receipt = self.files.get(key)?;
        let meta = std::fs::metadata(root.join(key)).ok()?;
        (receipt.mtime_ns == mtime_ns(&meta) && receipt.size == meta.len())
            .then_some(receipt.hash.as_str())
    }

    pub fn forget(&mut self, keys: &[String]) {
        for key in keys {
            self.files.remove(key);
        }
    }

    pub fn commit(&mut self) -> Result<u64, FreshnessError> {
        self.generation = self.generation.saturating_add(1);
        let payload = ReceiptsFile {
            version: RECEIPTS_VERSION,
            generation: self.generation,
            files: self.files.clone(),
        };
        let body = serde_json::to_string_pretty(&payload)
            .map_err(|e| FreshnessError(format!("receipts serialize: {e}")))?;
        std::fs::create_dir_all(&self.dir)
            .map_err(|e| FreshnessError(format!("receipts dir: {e}")))?;
        // Temp plus rename: a kill leaves the previous generation intact,
        // never a half-written receipt set beside complete index rows.
        let tmp = receipts_path(&self.dir).with_extension("json.tmp");
        std::fs::write(&tmp, body).map_err(|e| FreshnessError(format!("receipts write: {e}")))?;
        std::fs::rename(&tmp, receipts_path(&self.dir))
            .map_err(|e| FreshnessError(format!("receipts commit: {e}")))?;
        Ok(self.generation)
    }
}

pub fn record_indexed_files(
    index_dir: &Path,
    workspace_root: Option<&Path>,
    index: &DocumentIndex,
    files: &[PathBuf],
) -> Result<(), FreshnessError> {
    let root = workspace_root.unwrap_or_else(|| Path::new(""));
    let mut store = FreshnessStore::open_for_write(index_dir);
    for file in files {
        let key = file.to_string_lossy().to_string();
        if store.record_file(root, &key).is_err() {
            continue;
        }
        // Symbol evidence is best-effort: file gating never depends on it.
        if let Ok(Some((file_id, _, _))) = index.get_file_info(&key) {
            if let Ok(symbols) = index.find_symbols_by_file(file_id) {
                let hash = store
                    .files
                    .get(&key)
                    .map(|r| r.hash.clone())
                    .unwrap_or_default();
                store.record_symbols(&key, symbol_receipts(&symbols, &hash));
            }
        }
    }
    store.commit()?;
    Ok(())
}

pub fn forget_indexed_files(index_dir: &Path, files: &[String]) -> Result<(), FreshnessError> {
    let mut store = FreshnessStore::open_for_write(index_dir);
    store.forget(files);
    store.commit()?;
    Ok(())
}

#[cfg(test)]
mod cached_hash_tests {
    use super::*;

    #[test]
    fn cached_file_hash_reuses_matching_stature_without_writing() {
        let workspace = tempfile::tempdir().expect("workspace");
        let index_dir = tempfile::tempdir().expect("index");
        std::fs::write(workspace.path().join("worker.rs"), "pub fn worker() {}\n").expect("write");
        let mut store = FreshnessStore::open_for_write(index_dir.path());
        store
            .record_file(workspace.path(), "worker.rs")
            .expect("record");
        store.commit().expect("commit");
        let before = std::fs::read(index_dir.path().join(RECEIPTS_FILE)).expect("receipts");
        let reopened = match FreshnessStore::open(index_dir.path(), true) {
            StoreState::Clean(store) => store,
            StoreState::Dirty(reason) => panic!("receipts dirty: {reason}"),
        };
        let hash = reopened.cached_file_hash(workspace.path(), "worker.rs");
        assert!(hash.is_some());
        assert_eq!(hash, reopened.file_hash("worker.rs"));
        assert!(
            reopened
                .cached_file_hash(workspace.path(), "missing.rs")
                .is_none()
        );
        assert_eq!(
            std::fs::read(index_dir.path().join(RECEIPTS_FILE)).expect("receipts"),
            before
        );
    }
}
