//! Purpose document storage over the existing `DocumentIndex` schema.
//!
//! Purpose records ride the symbol schema fields (`doc_type =
//! "purpose"`, `file_path`, `name`, `kind`, `doc_comment`) with typed
//! provenance in the stored `context` JSON. No new engine, no schema
//! bump, no second ledger: writers require an active batch exactly
//! like symbol documents, and reads are bounded scans filtered here.

use crate::storage::{StorageError, StorageResult};
use tantivy::{
    TantivyDocument as Document, Term,
    collector::TopDocs,
    query::{BooleanQuery, Occur, TermQuery},
    schema::{IndexRecordOption, Value},
};

use super::DocumentIndex;

/// One stored purpose document before payload decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PurposeHit {
    /// Stored file path (subject label).
    pub file_path: String,
    /// Stored name (subject label mirrored).
    pub name: String,
    /// Stored kind (`file`, `directory`, or `crate`).
    pub kind: String,
    /// Purpose text.
    pub text: String,
    /// Stored context JSON (typed purpose payload).
    pub context_json: String,
}

/// Hard cap on purpose hits returned per lookup (collector capacity
/// guard; lifecycle callers pass `usize::MAX` and receive at most this
/// many purpose documents, which bound-checks pathological indexes).
const PURPOSE_RESULT_CAP: usize = 100_000;

impl DocumentIndex {
    /// Index one purpose record (active batch required, like symbols).
    ///
    /// Provenance JSON is supplied by the caller through the shared
    /// payload codec shape; this owner stores bytes only.
    pub fn index_purpose(
        &self,
        subject_label: &str,
        subject_kind: &str,
        purpose_text: &str,
        context_json: &str,
    ) -> StorageResult<()> {
        let writer_lock = common_core::sync::lock_read(&self.writer);
        let writer = writer_lock.as_ref().ok_or(StorageError::NoActiveBatch)?;
        let mut doc = Document::new();
        doc.add_text(self.schema.doc_type, "purpose");
        doc.add_text(self.schema.file_path, subject_label);
        doc.add_text(self.schema.name, subject_label);
        doc.add_text(self.schema.name_text, subject_label);
        doc.add_text(self.schema.kind, subject_kind);
        doc.add_text(self.schema.doc_comment, purpose_text);
        doc.add_text(self.schema.context, context_json);
        writer.add_document(doc)?;
        Ok(())
    }

    /// Delete purpose documents for one stored subject label.
    pub fn delete_purpose_for_label(&self, subject_label: &str) -> StorageResult<()> {
        let writer_lock = common_core::sync::lock_read(&self.writer);
        let writer = writer_lock.as_ref().ok_or(StorageError::NoActiveBatch)?;
        let query = BooleanQuery::new(vec![
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(self.schema.doc_type, "purpose"),
                    IndexRecordOption::Basic,
                )),
            ),
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    Term::from_field_text(self.schema.file_path, subject_label),
                    IndexRecordOption::Basic,
                )),
            ),
        ]);
        writer.delete_query(Box::new(query))?;
        Ok(())
    }

    /// Purpose documents in deterministic label order, bounded by
    /// `limit` (callers pass `usize::MAX` when they need every label,
    /// e.g. lifecycle pruning). Term-query on `doc_type`: cost tracks
    /// purpose-document count, never total index size.
    pub fn search_purpose(&self, limit: usize) -> StorageResult<Vec<PurposeHit>> {
        let searcher = self.reader.searcher();
        let query = TermQuery::new(
            Term::from_field_text(self.schema.doc_type, "purpose"),
            IndexRecordOption::Basic,
        );
        let top = TopDocs::with_limit(limit.clamp(1, PURPOSE_RESULT_CAP)).order_by_score();
        let addresses = searcher.search(&query, &top)?;
        let mut hits = Vec::new();
        for (_score, address) in addresses {
            let doc: Document = searcher.doc(address)?;
            hits.push(PurposeHit {
                file_path: doc
                    .get_first(self.schema.file_path)
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
                    .to_string(),
                name: doc
                    .get_first(self.schema.name)
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
                    .to_string(),
                kind: doc
                    .get_first(self.schema.kind)
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
                    .to_string(),
                text: doc
                    .get_first(self.schema.doc_comment)
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
                    .to_string(),
                context_json: doc
                    .get_first(self.schema.context)
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
                    .to_string(),
            });
        }
        hits.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then_with(|| a.name.cmp(&b.name))
                .then_with(|| a.kind.cmp(&b.kind))
        });
        hits.truncate(limit.max(1));
        Ok(hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn purpose_documents_round_trip_and_delete() {
        let dir = TempDir::new().expect("tempdir");
        let settings = crate::config::Settings::default();
        let index = DocumentIndex::new(dir.path(), &settings).expect("index builds");
        index.start_batch().expect("batch");
        index
            .index_purpose("src/worker.rs", "file", "Runs steps", "{\"v\":1}")
            .expect("purpose indexes");
        index
            .index_purpose("src/lib.rs", "file", "Library root", "{\"v\":1}")
            .expect("second purpose indexes");
        index.commit_batch().expect("commit");

        let hits = index.search_purpose(10).expect("scan");
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().any(|hit| hit.text == "Runs steps"));
        assert_eq!(index.document_count().expect("count"), 2);

        index.start_batch().expect("batch");
        index
            .delete_purpose_for_label("src/worker.rs")
            .expect("delete stages");
        index.commit_batch().expect("commit");
        let hits = index.search_purpose(10).expect("scan");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].file_path, "src/lib.rs");
    }
}
