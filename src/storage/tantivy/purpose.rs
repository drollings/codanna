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
    collector::{DocSetCollector, TopDocs},
    query::{BooleanQuery, Occur, Query, QueryParser, TermQuery},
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
        let top = TopDocs::with_limit(limit.clamp(1, PURPOSE_RESULT_CAP)).order_by_score();
        let addresses = searcher.search(&self.purpose_query(), &top)?;
        let mut hits = Vec::new();
        for (_score, address) in addresses {
            hits.push(self.purpose_hit(&searcher.doc(address)?));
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

    /// Bounded read-only purpose search over the existing purpose fields
    /// (`doc_type="purpose"` plus `doc_comment`/`name`/`name_text`).
    pub fn search_purpose_terms(
        &self,
        terms: &[String],
        limit: usize,
    ) -> StorageResult<Vec<PurposeHit>> {
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let searcher = self.reader.searcher();
        let query = self.purpose_text_query(terms)?;
        let top = TopDocs::with_limit(limit.clamp(1, PURPOSE_RESULT_CAP)).order_by_score();
        let addresses = searcher.search(&query, &top)?;
        let mut hits = Vec::new();
        for (_score, address) in addresses {
            let hit = self.purpose_hit(&searcher.doc(address)?);
            if !hits.iter().any(|existing: &PurposeHit| {
                existing.file_path == hit.file_path
                    && existing.name == hit.name
                    && existing.kind == hit.kind
            }) {
                hits.push(hit);
            }
        }
        hits.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then_with(|| a.name.cmp(&b.name))
                .then_with(|| a.kind.cmp(&b.kind))
        });
        Ok(hits)
    }

    /// Visit every purpose document, in unspecified order. Only purpose
    /// postings are visited; existing indexes need no new fields.
    pub(crate) fn for_each_purpose(&self, mut visit: impl FnMut(PurposeHit)) -> StorageResult<()> {
        let searcher = self.reader.searcher();
        for address in searcher.search(&self.purpose_query(), &DocSetCollector)? {
            visit(self.purpose_hit(&searcher.doc(address)?));
        }
        Ok(())
    }

    pub(crate) fn find_file_purpose(&self, label: &str) -> StorageResult<Option<PurposeHit>> {
        let searcher = self.reader.searcher();
        let term = |field, value| {
            Box::new(TermQuery::new(
                Term::from_field_text(field, value),
                IndexRecordOption::Basic,
            )) as Box<dyn Query>
        };
        let query = BooleanQuery::intersection(vec![
            Box::new(self.purpose_query()),
            term(self.schema.file_path, label),
            term(self.schema.kind, "file"),
        ]);
        searcher
            .search(&query, &TopDocs::with_limit(1).order_by_score())?
            .into_iter()
            .next()
            .map(|(_, address)| searcher.doc(address).map(|doc| self.purpose_hit(&doc)))
            .transpose()
            .map_err(Into::into)
    }

    fn purpose_query(&self) -> TermQuery {
        TermQuery::new(
            Term::from_field_text(self.schema.doc_type, "purpose"),
            IndexRecordOption::Basic,
        )
    }

    fn purpose_text_query(&self, terms: &[String]) -> StorageResult<Box<dyn Query>> {
        let discriminator: Box<dyn Query> = Box::new(self.purpose_query());
        let parser = QueryParser::for_index(
            &self.index,
            vec![
                self.schema.doc_comment,
                self.schema.name_text,
                self.schema.name,
            ],
        );
        let text_query: Box<dyn Query> = match parser.parse_query(&terms.join(" ")) {
            Ok(query) => query,
            Err(_) => {
                let shoulds: Vec<(Occur, Box<dyn Query>)> = terms
                    .iter()
                    .flat_map(|term| {
                        [
                            self.schema.doc_comment,
                            self.schema.name_text,
                            self.schema.name,
                        ]
                        .into_iter()
                        .map(move |field| {
                            (
                                Occur::Should,
                                Box::new(TermQuery::new(
                                    Term::from_field_text(field, term),
                                    IndexRecordOption::Basic,
                                )) as Box<dyn Query>,
                            )
                        })
                    })
                    .collect();
                Box::new(BooleanQuery::new(shoulds))
            }
        };
        Ok(Box::new(BooleanQuery::new(vec![
            (Occur::Must, discriminator),
            (Occur::Must, text_query),
        ])))
    }

    fn purpose_hit(&self, doc: &Document) -> PurposeHit {
        let text = |field| {
            doc.get_first(field)
                .and_then(|value| value.as_str())
                .unwrap_or_default()
                .to_string()
        };
        PurposeHit {
            file_path: text(self.schema.file_path),
            name: text(self.schema.name),
            kind: text(self.schema.kind),
            text: text(self.schema.doc_comment),
            context_json: text(self.schema.context),
        }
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
