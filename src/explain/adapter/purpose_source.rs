//! Read-only purpose-metadata source over indexed purpose documents.
//!
//! Serves purpose records through the docs lane: scored coverage and
//! heading fields ride the typed purpose payload, freshness and gaps
//! come from live-byte hash comparison, and admission/arbitration keep
//! code authority. Supplement gating is deterministic and structural:
//! purpose metadata answers only beside an empty code pool, never by
//! model confidence, and never displaces a healthy code answer.

use std::sync::Arc;

use crate::explain::adapter::payload::CodannaPayloadCodec;
use crate::purpose::PurposeRecord;
use crate::query::vocabulary::{term_grounded_in_forms, text_token_forms};

/// Documents scanned per lookup (storage scan is already bounded).
const SCAN_LIMIT: usize = 64;

/// One scored purpose hit ready to serve.
#[derive(Debug, Clone)]
pub struct PurposeCandidate {
    /// Rebuilt purpose record (provenance truth).
    pub record: PurposeRecord,
    /// Distinct query terms grounded in label, heading, or text.
    pub coverage: usize,
    /// A query term appears in the heading or label.
    pub heading_hit: bool,
    /// Freshness against live bytes.
    pub freshness: crate::query::Freshness,
}

/// Deterministic sufficiency gate for the purpose supplement: only a
/// code pool with no grounded row (no row covering any required term),
/// under a docs-wanting intent, may draw purpose docs. Ungrounded lead
/// rows are not code answers, and healthy code keeps precedence.
#[must_use]
pub const fn should_supplement(grounded_code_rows: usize, wants_docs: bool) -> bool {
    wants_docs && grounded_code_rows == 0
}

/// Read-only purpose source over the serving document index.
pub struct PurposeMetadataSource {
    index: Arc<crate::storage::DocumentIndex>,
    workspace_root: std::path::PathBuf,
}

impl PurposeMetadataSource {
    /// Build over serving index state (reads only).
    #[must_use]
    pub fn new(
        index: Arc<crate::storage::DocumentIndex>,
        workspace_root: std::path::PathBuf,
    ) -> Self {
        Self {
            index,
            workspace_root,
        }
    }

    fn live_hash(&self, record: &PurposeRecord) -> Option<String> {
        match &record.subject {
            crate::purpose::PurposeSubject::File(path) => {
                let full = if path.is_absolute() {
                    path.clone()
                } else {
                    self.workspace_root.join(path)
                };
                let text = std::fs::read_to_string(&full).ok()?;
                Some(crate::purpose::source_hash_for_text(&text))
            }
            crate::purpose::PurposeSubject::Directory(path) => {
                let full = if path.is_absolute() {
                    path.clone()
                } else {
                    self.workspace_root.join(path)
                };
                full.is_dir().then(|| record.source_hash.clone())
            }
            crate::purpose::PurposeSubject::Crate(path) => {
                let root = if path.is_absolute() {
                    path.clone()
                } else {
                    self.workspace_root.join(path)
                };
                let manifest = if root.ends_with("Cargo.toml") {
                    root
                } else {
                    root.join("Cargo.toml")
                };
                manifest.is_file().then(|| record.source_hash.clone())
            }
        }
    }

    /// Scored, freshness-checked candidates for one query.
    #[must_use]
    pub fn candidates(&self, terms: &[String], limit: usize) -> Vec<PurposeCandidate> {
        let Ok(hits) = self.index.search_purpose(SCAN_LIMIT) else {
            return Vec::new();
        };
        let mut candidates = Vec::new();
        for hit in hits {
            let Ok(value) = serde_json::from_str::<serde_json::Value>(&hit.context_json) else {
                continue;
            };
            let Some(payload) = CodannaPayloadCodec::decode_purpose(&value) else {
                continue;
            };
            let record = payload.to_record(&hit.text);
            let heading_forms = text_token_forms(&payload.heading);
            let label_forms = text_token_forms(&payload.subject_label);
            let text_forms = text_token_forms(&hit.text);
            let heading_hit = terms.iter().any(|term| {
                term_grounded_in_forms(term, &heading_forms)
                    || term_grounded_in_forms(term, &label_forms)
            });
            let coverage = terms
                .iter()
                .filter(|term| {
                    term_grounded_in_forms(term, &heading_forms)
                        || term_grounded_in_forms(term, &label_forms)
                        || term_grounded_in_forms(term, &text_forms)
                })
                .count();
            if coverage == 0 {
                continue;
            }
            let freshness = record.freshness(self.live_hash(&record).as_deref());
            candidates.push(PurposeCandidate {
                record,
                coverage,
                heading_hit,
                freshness,
            });
        }
        // Task-value order: coverage, then freshness, then reviewed,
        // then label. Producer confidence never participates.
        candidates.sort_by(|a, b| {
            b.coverage
                .cmp(&a.coverage)
                .then_with(|| freshness_rank(a.freshness).cmp(&freshness_rank(b.freshness)))
                .then_with(|| reviewed_rank(&a.record).cmp(&reviewed_rank(&b.record)))
                .then_with(|| a.record.citation().cmp(&b.record.citation()))
        });
        candidates.truncate(limit.max(1));
        candidates
    }

    /// Serve candidates as generic doc records plus named gaps.
    #[must_use]
    pub fn collect(
        &self,
        terms: &[String],
        limit: usize,
    ) -> (
        Vec<fluent_grounding::grounded::DocRecord>,
        Vec<crate::query::Gap>,
    ) {
        let candidates = self.candidates(terms, limit);
        let mut docs = Vec::new();
        let mut gaps = Vec::new();
        for candidate in &candidates {
            let record = &candidate.record;
            let citation = fluent_grounding::grounded::Citation::new(
                record.citation(),
                "file",
                record.subject.label(),
            );
            let mut doc = fluent_grounding::grounded::DocRecord::new(
                fluent_grounding::grounded::EvidenceId::new(format!(
                    "purpose:{}",
                    record.subject.key()
                )),
                citation,
                record.purpose.clone(),
            );
            doc.freshness = match candidate.freshness {
                crate::query::Freshness::Fresh => fluent_grounding::grounded::Freshness::Fresh,
                crate::query::Freshness::Stale => fluent_grounding::grounded::Freshness::Stale,
                crate::query::Freshness::Unverified => {
                    fluent_grounding::grounded::Freshness::Unverified
                }
            };
            // Direct-topic bar shared with indexed docs: a heading/label
            // hit, or full term coverage in the purpose text, counts as
            // the maximal-topic signal admission and arbitration read.
            let direct = candidate.heading_hit || candidate.coverage >= terms.len().max(1);
            doc.payload = CodannaPayloadCodec::encode_purpose(record, candidate.coverage, direct);
            let live = self.live_hash(record);
            for gap in record.gaps(live.as_deref()) {
                gaps.push(gap);
            }
            docs.push(doc);
        }
        (docs, gaps)
    }
}

fn freshness_rank(freshness: crate::query::Freshness) -> u8 {
    match freshness {
        crate::query::Freshness::Fresh => 0,
        crate::query::Freshness::Unverified => 1,
        crate::query::Freshness::Stale => 2,
    }
}

fn reviewed_rank(record: &PurposeRecord) -> u8 {
    match record.review_state {
        crate::purpose::PurposeReviewState::Reviewed => 0,
        crate::purpose::PurposeReviewState::Unreviewed => 1,
    }
}

impl fluent_grounding::grounded::EvidenceSource for PurposeMetadataSource {
    fn name(&self) -> &str {
        "purpose-metadata"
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
        let (docs, gaps) = self.collect(&terms, request.max_docs.max(1));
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
    use crate::purpose::{PurposeOrigin, PurposeReviewState, PurposeSubject};
    use std::path::PathBuf;

    fn index_with(
        records: &[PurposeRecord],
    ) -> (tempfile::TempDir, Arc<crate::storage::DocumentIndex>) {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = crate::config::Settings::default();
        let index =
            Arc::new(crate::storage::DocumentIndex::new(dir.path(), &settings).expect("index"));
        index.start_batch().expect("batch");
        for record in records {
            let kind = match &record.subject {
                PurposeSubject::File(_) => "file",
                PurposeSubject::Directory(_) => "directory",
                PurposeSubject::Crate(_) => "crate",
            };
            let context = CodannaPayloadCodec::encode_purpose(record, 0, false);
            index
                .index_purpose(
                    &record.subject.label(),
                    kind,
                    &record.purpose,
                    &serde_json::to_string(&context).expect("context json"),
                )
                .expect("purpose stages");
        }
        index.commit_batch().expect("commit");
        (dir, index)
    }

    #[test]
    fn candidates_score_freshness_and_gaps() {
        let workspace = tempfile::tempdir().expect("workspace");
        let body = "pub fn worker_step() {}\n";
        std::fs::write(workspace.path().join("worker.rs"), body).expect("source write");
        let fresh = PurposeRecord::new(
            PurposeSubject::File(PathBuf::from("worker.rs")),
            "Runs one depot roster step",
            PurposeOrigin::CommentDerived,
            PurposeReviewState::Unreviewed,
            crate::purpose::source_hash_for_text(body),
        );
        let archived = PurposeRecord::new(
            PurposeSubject::File(PathBuf::from("gone.rs")),
            "Depot roster archive note",
            PurposeOrigin::Synthesized,
            PurposeReviewState::Unreviewed,
            "missing-hash",
        );
        let (_index_dir, index) = index_with(&[fresh, archived]);
        let source = PurposeMetadataSource::new(index, workspace.path().to_path_buf());
        let terms = crate::explain::docs::required_terms("depot roster");
        let (docs, gaps) = source.collect(&terms, 5);
        assert_eq!(docs.len(), 2, "both records match depot roster");
        assert_eq!(
            docs[0].freshness,
            fluent_grounding::grounded::Freshness::Fresh
        );
        assert!(docs[0].citation.key.contains("worker.rs"));
        assert!(
            gaps.iter().any(|gap| gap.kind == "archived-metadata"),
            "archived record must name its gap: {gaps:?}"
        );
        let payload =
            CodannaPayloadCodec::decode_purpose(&docs[0].payload).expect("purpose payload");
        assert_eq!(payload.origin, "comment-derived");
    }

    #[test]
    fn sufficiency_gate_requires_empty_code_pool() {
        assert!(should_supplement(0, true));
        assert!(!should_supplement(1, true));
        assert!(!should_supplement(0, false));
    }
}
