//! Read-only document-collection source over an existing store.
//!
//! One lookup over `DocumentStore::open_existing` serving
//! live-byte-verified sections through the shared docs rules. The
//! hierarchical section-tree index is queried first (branch outline +
//! matched sections); stores from older versions fall back to the flat
//! chunk lexical path. Never creates or syncs a store, never warms
//! providers, never writes: `sync_on_read` settings are ignored on this
//! path by construction (only `open_existing` + read-only search are called).

use std::sync::Arc;

/// Collections consulted per lookup, in sorted name order.
const LOOKUP_COLLECTIONS: usize = 2;
/// Hits scanned per collection.
const LOOKUP_HITS: usize = 5;
/// Sections served per lookup.
const LOOKUP_SECTIONS: usize = 5;

/// Read-only source over configured document collections.
pub struct DocumentCollectionSource {
    settings: Arc<crate::config::Settings>,
}

impl DocumentCollectionSource {
    /// Build over serving settings (no store is opened yet).
    #[must_use]
    pub fn new(settings: Arc<crate::config::Settings>) -> Self {
        Self { settings }
    }

    /// True when documents are enabled and at least one collection is
    /// configured. Store presence is checked at lookup time.
    #[must_use]
    pub fn configured(&self) -> bool {
        self.settings.documents.enabled && !self.settings.documents.collections.is_empty()
    }

    /// True when an existing store is present without creating anything.
    #[must_use]
    pub fn store_present(&self) -> bool {
        self.settings
            .index_path
            .join("documents/tantivy/meta.json")
            .exists()
    }

    fn collection_roots(&self) -> Vec<(String, Vec<std::path::PathBuf>)> {
        let root = crate::query::workspace_dir(self.settings.workspace_root.as_deref());
        let mut names: Vec<&String> = self.settings.documents.collections.keys().collect();
        names.sort();
        let mut out = Vec::new();
        for name in names {
            let Some(collection) = self.settings.documents.collections.get(name) else {
                continue;
            };
            let paths: Vec<_> = collection
                .paths
                .iter()
                .filter_map(|path| root.join(path).canonicalize().ok())
                .collect();
            if !paths.is_empty() {
                out.push((name.clone(), paths));
            }
        }
        out
    }

    /// Bounded read-only collection lookup: verified sections plus any
    /// loud gap for a configured-but-missing store. Unconfigured
    /// collections stay silent (optional source).
    #[must_use]
    pub fn collect(
        &self,
        query: &str,
        terms: &[String],
        limit: usize,
    ) -> (
        Vec<crate::explain::docs::DocSection>,
        Vec<crate::query::Gap>,
    ) {
        if !self.configured() {
            return (Vec::new(), Vec::new());
        }
        let roots = self.collection_roots();
        if roots.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let store_path = self.settings.index_path.join("documents");
        let store = match crate::documents::DocumentStore::open_existing(&store_path) {
            Ok(store) => store,
            Err(error) => {
                return (
                    Vec::new(),
                    vec![crate::query::Gap {
                        kind: "docs-index-unavailable".to_string(),
                        detail: format!(
                            "indexed documentation unavailable: {error}; deterministic fallback serving"
                        ),
                    }],
                );
            }
        };
        let search_text = terms.join(" ");
        let search_text = if search_text.trim().is_empty() {
            query.to_string()
        } else {
            search_text
        };
        let workspace = crate::query::workspace_dir(self.settings.workspace_root.as_deref());
        let cap = limit.clamp(1, LOOKUP_SECTIONS);
        let scoped: Vec<(String, Vec<std::path::PathBuf>)> =
            roots.iter().take(LOOKUP_COLLECTIONS).cloned().collect();
        let mut sections: Vec<crate::explain::docs::DocSection> = Vec::new();
        for mut section in crate::explain::docs::collect_tree_candidates(
            &store,
            &scoped,
            Some(&workspace),
            &search_text,
            terms,
            cap,
        ) {
            if sections.len() >= cap {
                break;
            }
            if !crate::explain::docs::admit_verified_section(&mut section, terms) {
                continue;
            }
            if sections
                .iter()
                .any(|s| s.file == section.file && s.heading == section.heading)
            {
                continue;
            }
            sections.push(section);
        }
        if !sections.is_empty() {
            return (sections, Vec::new());
        }
        for (collection, paths) in &scoped {
            if sections.len() >= cap {
                break;
            }
            let Ok(found) = store.search_lexical(&crate::documents::SearchQuery {
                text: search_text.clone(),
                collection: Some(collection.clone()),
                limit: LOOKUP_HITS,
                ..Default::default()
            }) else {
                continue;
            };
            for hit in found.iter().take(LOOKUP_HITS) {
                if sections.len() >= cap {
                    break;
                }
                let Some(mut section) = crate::explain::docs::from_store_hit_with_workspace(
                    hit,
                    paths,
                    Some(&workspace),
                    terms,
                ) else {
                    continue;
                };
                if !crate::explain::docs::admit_verified_section(&mut section, terms) {
                    continue;
                }
                if sections
                    .iter()
                    .any(|s| s.file == section.file && s.heading == section.heading)
                {
                    continue;
                }
                sections.push(section);
            }
        }
        (sections, Vec::new())
    }
}

impl fluent_grounding::grounded::EvidenceSource for DocumentCollectionSource {
    fn name(&self) -> &str {
        "document-collection"
    }

    fn lookup(
        &self,
        request: fluent_grounding::grounded::LookupRequest,
    ) -> fluent_grounding::grounded::SourceFuture<'_> {
        let query = if request.query.trim().is_empty() {
            request.terms.join(" ")
        } else {
            request.query.clone()
        };
        let terms = if request.terms.is_empty() {
            crate::explain::docs::required_terms(&query)
        } else {
            request.terms.clone()
        };
        let limit = request.max_docs.max(1);
        let (sections, gaps) = self.collect(&query, &terms, limit);
        let docs = sections
            .iter()
            .map(crate::explain::adapter::source::to_generic_doc)
            .collect();
        let gaps = gaps
            .iter()
            .map(crate::explain::adapter::source::to_generic_gap)
            .collect();
        Box::pin(async move {
            Ok(fluent_grounding::grounded::SourceBatch {
                records: Vec::new(),
                docs,
                gaps,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source_with_store() -> (tempfile::TempDir, Arc<crate::config::Settings>) {
        let dir = tempfile::tempdir().expect("tempdir");
        let docs_dir = dir.path().join("docs");
        std::fs::create_dir_all(&docs_dir).expect("docs dir");
        std::fs::write(
            docs_dir.join("guide.md"),
            "# Scheduling contract\nThe scheduling contract runs one step per request.\n",
        )
        .expect("guide write");
        let store_path = dir.path().join("index/documents");
        let mut store = crate::documents::DocumentStore::new(
            &store_path,
            crate::vector::VectorDimension::new(4).expect("dimension"),
        )
        .expect("store builds");
        let collection = crate::documents::CollectionConfig {
            paths: vec![docs_dir.clone()],
            patterns: vec!["**/*.md".to_string()],
            ..Default::default()
        };
        store
            .index_collection(
                "guide",
                &collection,
                &crate::documents::ChunkingConfig::default(),
            )
            .expect("collection indexes");
        drop(store);

        let mut settings = crate::config::Settings {
            index_path: dir.path().join("index"),
            workspace_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        settings.documents.sync_on_read = true;
        settings
            .documents
            .collections
            .insert("guide".to_string(), collection);
        (dir, Arc::new(settings))
    }

    fn snapshot(root: &std::path::Path) -> Vec<u8> {
        fn walk(dir: &std::path::Path, out: &mut Vec<u8>) {
            let mut entries: Vec<_> = std::fs::read_dir(dir)
                .expect("read dir")
                .filter_map(Result::ok)
                .collect();
            entries.sort_by_key(|e| e.path());
            for entry in entries {
                let path = entry.path();
                out.extend_from_slice(path.to_string_lossy().as_bytes());
                if path.is_dir() {
                    walk(&path, out);
                } else if path.is_file() {
                    out.extend_from_slice(&std::fs::read(&path).expect("read file"));
                }
            }
        }
        let mut out = Vec::new();
        walk(root, &mut out);
        out
    }

    #[test]
    fn collection_source_serves_verified_sections_read_only() {
        let (dir, settings) = source_with_store();
        let source = DocumentCollectionSource::new(Arc::clone(&settings));
        assert!(source.configured());
        assert!(source.store_present());
        let index_root = settings.index_path.clone();
        let before = snapshot(&index_root);
        let (sections, gaps) = source.collect(
            "scheduling contract",
            &crate::explain::docs::required_terms("scheduling contract"),
            5,
        );
        assert!(gaps.is_empty(), "present store needs no gap: {gaps:?}");
        assert!(
            sections
                .iter()
                .any(|s| s.heading.contains("Scheduling") && s.store_verified),
            "verified scheduling section must serve: {sections:?}"
        );
        assert_eq!(
            snapshot(&index_root),
            before,
            "reads never sync or write the store, even with sync_on_read"
        );
        drop(dir);
    }

    #[test]
    fn missing_store_names_gap_and_unconfigured_stays_silent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut settings = crate::config::Settings {
            index_path: dir.path().join("index"),
            workspace_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        settings.documents.collections.insert(
            "guide".to_string(),
            crate::documents::CollectionConfig {
                paths: vec![dir.path().to_path_buf()],
                ..Default::default()
            },
        );
        let source = DocumentCollectionSource::new(Arc::new(settings));
        let (sections, gaps) = source.collect("anything", &["anything".to_string()], 5);
        assert!(sections.is_empty());
        assert_eq!(gaps.len(), 1);
        assert_eq!(gaps[0].kind, "docs-index-unavailable");

        let plain = DocumentCollectionSource::new(Arc::new(crate::config::Settings::default()));
        let (sections, gaps) = plain.collect("anything", &["anything".to_string()], 5);
        assert!(
            sections.is_empty() && gaps.is_empty(),
            "optional source stays silent"
        );
    }
}
