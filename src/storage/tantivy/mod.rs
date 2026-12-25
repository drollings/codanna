//! Tantivy-based full-text search for documentation and code
//!
//! This module provides rich full-text search capabilities using Tantivy,
//! enabling semantic search across documentation, code, and symbols.

use super::StorageResult;
use crate::{SymbolId, SymbolKind};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::RwLock;
use tantivy::{
    Index, IndexReader, IndexSettings, IndexWriter, ReloadPolicy, TantivyDocument as Document,
    directory::MmapDirectory,
    tokenizer::{NgramTokenizer, TextAnalyzer},
};

mod capability_node;
mod codec;
mod purpose;
mod query;
mod schema;
mod writer;

pub use codec::VectorMetadata;
pub use purpose::PurposeHit;
pub use schema::IndexSchema;

/// Search result with rich metadata
#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    pub symbol_id: SymbolId,
    pub name: String,
    pub kind: SymbolKind,
    pub file_path: String,
    /// 1-indexed editor line of the symbol's definition start
    pub line: u32,
    /// 0-indexed column (machine coordinate)
    pub column: u16,
    pub doc_comment: Option<String>,
    pub signature: Option<String>,
    pub module_path: String,
    /// Stored language identifier (e.g. "rust", "java"); None on rows
    /// persisted before the language field existed
    pub language_id: Option<String>,
    /// Stored test attribution; None on older indexes or unknown rows.
    #[serde(skip)]
    pub is_test: Option<bool>,
    /// Stored visibility code (0 public, 1 crate, 2 module, 3 private);
    /// None on older indexes.
    #[serde(skip)]
    pub visibility: Option<u8>,
    pub score: f32,
    pub highlights: Vec<TextHighlight>,
    pub context: Option<String>,
}

/// Highlighted text region
#[derive(Debug, Clone, Serialize)]
pub struct TextHighlight {
    pub field: String,
    pub start: usize,
    pub end: usize,
}

/// Document index for full-text search
pub struct DocumentIndex {
    index: Index,
    reader: IndexReader,
    schema: IndexSchema,
    index_path: PathBuf,
    pub(crate) writer: RwLock<Option<IndexWriter<Document>>>,
    /// Tantivy heap size in bytes
    heap_size: usize,
    /// Maximum retry attempts for transient errors
    max_retry_attempts: u32,
    /// Pending symbol counter during batch operations
    pending_symbol_counter: Mutex<Option<u32>>,
    /// Pending file counter during batch operations
    pending_file_counter: Mutex<Option<u32>>,
    /// Symbol ids already staged in the active batch, preventing duplicate
    /// symbol documents for one id at the write boundary.
    pending_symbol_ids: Mutex<std::collections::HashSet<u32>>,
    /// Bases for decoding stored file paths into the emitted contract
    /// shape (relative to the containing indexed root). Stored paths keep
    /// full provenance (workspace-relative in-tree, absolute out-of-tree)
    /// because incremental diffing and the watcher key on them; the
    /// relativization applies at symbol materialization only. Ordered
    /// workspace_root first, then registered roots longest-first.
    strip_bases: Vec<PathBuf>,
}

impl std::fmt::Debug for DocumentIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DocumentIndex")
            .field("index_path", &self.index_path)
            .field("schema", &self.schema)
            .finish()
    }
}

impl DocumentIndex {
    /// Create a new document index
    pub fn new(
        index_path: impl AsRef<Path>,
        settings: &crate::config::Settings,
    ) -> StorageResult<Self> {
        let index_path = index_path.as_ref().to_path_buf();
        std::fs::create_dir_all(&index_path)?;

        // Extract and validate heap size
        let heap_size = settings.indexing.tantivy_heap_mb * 1_000_000;
        let heap_size = heap_size.clamp(10_000_000, 1_000_000_000); // 10MB-1GB

        let max_retry_attempts = settings.indexing.max_retry_attempts;

        let (schema, index_schema) = IndexSchema::build();

        // Create or open the index. An existing index must carry every
        // field this binary queries/writes; an older schema is refused with
        // a named rebuild diagnostic instead of silently mixing field ids.
        let existing = index_path.join("meta.json").exists();
        let index = if existing {
            let opened = Index::open_in_dir(&index_path)?;
            let stored = opened.schema();
            let missing: Vec<String> = schema
                .fields()
                .filter_map(|(field, _)| {
                    let name = schema.get_field_name(field);
                    stored.get_field(name).is_err().then(|| name.to_string())
                })
                .collect();
            if !missing.is_empty() || stored.num_fields() != schema.num_fields() {
                return Err(crate::storage::StorageError::IndexRebuildRequired {
                    detail: format!(
                        "Tantivy index at {} predates this binary's schema (missing fields: {}); run 'codanna index --force' to rebuild the index",
                        index_path.display(),
                        if missing.is_empty() {
                            "field-count mismatch".to_string()
                        } else {
                            missing.join(", ")
                        }
                    ),
                });
            }
            opened
        } else {
            let dir = MmapDirectory::open(&index_path)?;
            Index::create(dir, schema, IndexSettings::default())?
        };

        // Register custom tokenizer for partial matching (ngram with min_gram=3, max_gram=10)
        // This allows "Archive" to match "ArchiveAppService"
        let ngram_tokenizer =
            TextAnalyzer::builder(NgramTokenizer::new(3, 10, false).unwrap()).build();
        index.tokenizers().register("ngram", ngram_tokenizer);

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        // If opening existing index, reload to get latest segments
        if existing {
            reader.reload()?;
        }

        Ok(Self {
            index,
            reader,
            schema: index_schema,
            index_path,
            writer: RwLock::new(None),
            heap_size,
            max_retry_attempts,
            pending_symbol_counter: Mutex::new(None),
            pending_file_counter: Mutex::new(None),
            pending_symbol_ids: Mutex::new(std::collections::HashSet::new()),
            strip_bases: Self::collect_strip_bases(settings),
        })
    }

    fn collect_strip_bases(settings: &crate::config::Settings) -> Vec<PathBuf> {
        let mut bases = Vec::new();
        if let Some(root) = &settings.workspace_root {
            bases.push(root.canonicalize().unwrap_or_else(|_| root.clone()));
        }
        let mut roots: Vec<PathBuf> = settings
            .indexing
            .indexed_paths
            .iter()
            .chain(settings.indexed_paths_cache.iter())
            .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
            .collect();
        roots.sort_by_key(|p| std::cmp::Reverse(p.as_os_str().len()));
        for root in roots {
            if !bases.contains(&root) {
                bases.push(root);
            }
        }
        bases
    }

    /// Decode a stored file path into the emitted contract shape: an
    /// absolute path under a registered base returns relative to it;
    /// already-relative and unmatched absolute paths return None and the
    /// caller keeps the stored form (fail-safe, never mangles).
    pub fn to_portable_file_path(&self, stored: &str) -> Option<String> {
        // Emission contract: every emitted relative path is portable-form
        // (`/`) on every platform; stored bytes stay native. Base matching
        // is the storage-coupled half; the formatting policy is
        // `parsing::paths::portable_join`.
        let path = Path::new(stored);
        if path.is_relative() {
            return crate::parsing::paths::portable_join(path);
        }
        for base in &self.strip_bases {
            if let Ok(rel) = path.strip_prefix(base) {
                if let Some(portable) = crate::parsing::paths::portable_join(rel) {
                    return Some(portable);
                }
            }
        }
        // Unmatched absolutes render verbatim-free; the identity case
        // stays None so callers keep the zero-copy stored fallback.
        let rendered = crate::parsing::paths::render_absolute_path(path);
        if rendered.as_os_str() != path.as_os_str() {
            return Some(rendered.to_string_lossy().into_owned());
        }
        None
    }

    /// Get the path where the index is stored
    ///
    /// TODO: Potential use cases for this method:
    /// - Recreating the index if corrupted
    /// - Moving or copying the index to another location
    /// - Displaying index location in diagnostics or status commands
    /// - Cleaning up the entire index directory
    /// - Backing up the index data
    pub fn path(&self) -> &Path {
        &self.index_path
    }

    // Internal methods for storage operations (accessible within crate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FileId;

    use tempfile::TempDir;

    #[test]
    fn test_document_index_creation() {
        let temp_dir = TempDir::new().unwrap();
        let settings = crate::config::Settings::default();
        let index = DocumentIndex::new(temp_dir.path(), &settings).unwrap();

        assert_eq!(index.document_count().unwrap(), 0);
    }

    #[test]
    fn test_document_index_debug_impl() {
        let temp_dir = TempDir::new().unwrap();

        // Test Debug without vector support
        let settings = crate::config::Settings::default();
        let index = DocumentIndex::new(temp_dir.path(), &settings).unwrap();
        let debug_str = format!("{index:?}");
        assert!(debug_str.contains("DocumentIndex"));
        assert!(debug_str.contains("index_path"));
    }

    fn term_count(index: &DocumentIndex, field: tantivy::schema::Field, term: &str) -> usize {
        use tantivy::{Term, collector::Count, query::TermQuery, schema::IndexRecordOption};
        let searcher = index.reader.searcher();
        let query = TermQuery::new(Term::from_field_text(field, term), IndexRecordOption::Basic);
        searcher.search(&query, &Count).unwrap()
    }

    #[test]
    fn search_projection_fields_populate_and_round_trip() {
        let temp_dir = TempDir::new().unwrap();
        let settings = crate::config::Settings::default();
        let index = DocumentIndex::new(temp_dir.path(), &settings).unwrap();
        index.start_batch().unwrap();
        let http = crate::Symbol::new(
            SymbolId::new(1).unwrap(),
            "HTTPServer",
            SymbolKind::Struct,
            FileId::new(1).unwrap(),
            crate::Range::new(1, 0, 9, 0),
        )
        .with_module_path("crate::http_server")
        .with_signature("pub struct HTTPServer");
        let resume = crate::Symbol::new(
            SymbolId::new(2).unwrap(),
            "RésuméLoader",
            SymbolKind::Function,
            FileId::new(2).unwrap(),
            crate::Range::new(3, 0, 7, 0),
        )
        .with_module_path("crate::profile::loader")
        .with_signature("pub fn resume_loader()");
        index
            .add_document(&http, "src/server/http_parser.rs")
            .unwrap();
        index
            .add_document(&resume, "src/profile/résumé_loader.rs")
            .unwrap();
        index.commit_batch().unwrap();

        assert_eq!(term_count(&index, index.schema.name_lower, "httpserver"), 1);
        assert_eq!(
            term_count(&index, index.schema.name_lower, "resumeloader"),
            1
        );
        assert_eq!(term_count(&index, index.schema.name_segments, "http"), 1);
        assert_eq!(term_count(&index, index.schema.name_segments, "server"), 1);
        assert_eq!(term_count(&index, index.schema.name_segments, "resume"), 1);
        assert_eq!(term_count(&index, index.schema.name_segments, "loader"), 1);
        assert_eq!(term_count(&index, index.schema.path_text, "server"), 1);
        assert_eq!(term_count(&index, index.schema.module_text, "http"), 1);
        assert_eq!(term_count(&index, index.schema.module_text, "profile"), 1);

        let found = index
            .find_symbol_by_id(SymbolId::new(1).unwrap())
            .unwrap()
            .expect("symbol round-trips");
        assert_eq!(found.name.as_ref(), "HTTPServer");
        assert_eq!(found.module_path.as_deref(), Some("crate::http_server"));
        assert_eq!(found.file_path.as_ref(), "src/server/http_parser.rs");
        let results = index.search("HTTPServer", 10, None, None, None).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].symbol_id, SymbolId::new(1).unwrap());
    }

    #[test]
    fn old_schema_index_is_refused_with_named_rebuild_diagnostic() {
        use tantivy::{
            Index, IndexSettings,
            directory::MmapDirectory,
            schema::{STRING, SchemaBuilder},
        };
        let temp_dir = TempDir::new().unwrap();
        let mut builder = SchemaBuilder::default();
        let _ = builder.add_text_field("doc_type", STRING);
        let _ = builder.add_text_field("relation_provenance", STRING);
        let dir = MmapDirectory::open(temp_dir.path()).unwrap();
        let legacy = Index::create(dir, builder.build(), IndexSettings::default()).unwrap();
        drop(legacy);
        let err = DocumentIndex::new(temp_dir.path(), &crate::config::Settings::default())
            .expect_err("old schema must refuse open");
        match err {
            crate::storage::StorageError::IndexRebuildRequired { detail } => {
                assert!(detail.contains("name_segments"), "{detail}");
                assert!(detail.contains("codanna index --force"), "{detail}");
            }
            other => panic!("expected rebuild diagnostic, got {other:?}"),
        }
    }

    #[test]
    fn search_projection_index_size_is_measured_and_bound() {
        fn dir_size(path: &Path) -> u64 {
            let mut total = 0u64;
            for entry in std::fs::read_dir(path).unwrap() {
                let entry = entry.unwrap();
                let meta = entry.metadata().unwrap();
                if meta.is_dir() {
                    total += dir_size(&entry.path());
                } else {
                    total += meta.len();
                }
            }
            total
        }
        let temp_dir = TempDir::new().unwrap();
        let settings = crate::config::Settings::default();
        let index = DocumentIndex::new(temp_dir.path(), &settings).unwrap();
        index.start_batch().unwrap();
        for i in 0..200u32 {
            let symbol = crate::Symbol::new(
                SymbolId::new(i + 1).unwrap(),
                format!("HttpServerHandler{i:04}"),
                SymbolKind::Function,
                FileId::new(1).unwrap(),
                crate::Range::new(i, 0, i + 3, 0),
            )
            .with_module_path("crate::search::http_server::handler");
            index
                .add_document(&symbol, "src/search/http_server/handler.rs")
                .unwrap();
        }
        index.commit_batch().unwrap();
        let bytes = dir_size(temp_dir.path());
        assert!(bytes > 0);
        assert!(bytes < 16_000_000, "projection index grew to {bytes} bytes");
        eprintln!("search projection fixture index bytes: {bytes}");
    }

    // ==================== Language Filtering Tests ====================
    // TDD tests for Sprint 4: Task 4.1 - Language filtering support
}
