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
use crate::storage::tantivy::PurposeHit;

/// Maximum source files verified per lookup, after matching metadata.
const VERIFY_LIMIT: usize = 64;
/// Extra top candidates kept beyond the serving limit for bounded live
/// verification when the bounded lookup path is enabled.
pub const PURPOSE_VERIFY_SLACK: usize = 2;

/// Bounded verification shortlist length for one lookup: `limit + slack`,
/// capped by the historical `VERIFY_LIMIT` maximum (never below `limit`).
#[must_use]
pub fn purpose_verify_shortlist(limit: usize) -> usize {
    limit
        .max(1)
        .saturating_add(PURPOSE_VERIFY_SLACK)
        .min(VERIFY_LIMIT.max(limit.max(1)))
}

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

/// Deterministic supplement gate with the low-precedence opt-in: legacy
/// empty-code-only behavior when disabled; enabled allows purpose docs
/// beside grounded code only through the existing docs admission and
/// arbitration rules (code authority stays downstream, never judge-labeled).
#[must_use]
pub const fn should_supplement_with_policy(
    grounded_code_rows: usize,
    wants_docs: bool,
    low_precedence_enabled: bool,
) -> bool {
    if !wants_docs {
        return false;
    }
    grounded_code_rows == 0 || low_precedence_enabled
}

/// Read-only purpose source over the serving document index.
pub struct PurposeMetadataSource {
    index: Arc<crate::storage::DocumentIndex>,
    workspace_root: std::path::PathBuf,
    bounded_lookup: bool,
    index_dir: Option<std::path::PathBuf>,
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
            bounded_lookup: false,
            index_dir: None,
        }
    }

    /// Enable the bounded existing-field lookup and reduced verification
    /// shortlist (default off keeps the legacy scan path).
    #[must_use]
    pub fn with_bounded_lookup(mut self, bounded_lookup: bool) -> Self {
        self.bounded_lookup = bounded_lookup;
        self
    }

    /// Reuse read-only freshness receipts when their stature is still valid.
    #[must_use]
    pub fn with_receipts(mut self, index_dir: std::path::PathBuf) -> Self {
        self.index_dir = Some(index_dir);
        self
    }

    fn live_hash(
        &self,
        record: &PurposeRecord,
        receipts: Option<&crate::indexing::freshness::FreshnessStore>,
    ) -> Option<String> {
        let crate::purpose::PurposeSubject::File(path) = &record.subject else {
            // No aggregate hash recipe is stored for directory or crate subjects.
            return None;
        };
        if record.archived {
            return None;
        }
        if let Some(receipts) = receipts {
            let relative = path.to_string_lossy().replace('\\', "/");
            if let Some(hash) = receipts.cached_file_hash(&self.workspace_root, &relative) {
                return Some(hash.to_string());
            }
            let absolute = self.workspace_root.join(path);
            if let Some(hash) = receipts.cached_file_hash(
                std::path::Path::new(""),
                absolute.to_string_lossy().as_ref(),
            ) {
                return Some(hash.to_string());
            }
        }
        let text = std::fs::read_to_string(self.workspace_root.join(path)).ok()?;
        Some(crate::purpose::source_hash_for_text(&text))
    }

    /// Scored, freshness-checked candidates for one query.
    #[must_use]
    pub fn candidates(&self, terms: &[String], limit: usize) -> Vec<PurposeCandidate> {
        self.match_candidates(terms, limit)
            .map_or_else(|_| Vec::new(), |(rows, _)| rows)
    }

    fn match_candidates(
        &self,
        terms: &[String],
        limit: usize,
    ) -> crate::storage::StorageResult<(Vec<PurposeCandidate>, usize)> {
        let mut candidates = Vec::new();
        if terms.is_empty() {
            return Ok((candidates, 0));
        }
        let score_hit = |hit: &PurposeHit| -> Option<PurposeCandidate> {
            let value = serde_json::from_str::<serde_json::Value>(&hit.context_json).ok()?;
            let payload = CodannaPayloadCodec::decode_purpose(&value)?;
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
                return None;
            }
            Some(PurposeCandidate {
                record,
                coverage,
                heading_hit,
                freshness: crate::query::Freshness::Unverified,
            })
        };
        if self.bounded_lookup {
            let hits = self
                .index
                .search_purpose_terms(terms, VERIFY_LIMIT.max(limit))?;
            for hit in &hits {
                if let Some(candidate) = score_hit(hit) {
                    candidates.push(candidate);
                }
            }
        } else {
            self.index.for_each_purpose(|hit| {
                if let Some(candidate) = score_hit(&hit) {
                    candidates.push(candidate);
                }
            })?;
        }
        // Only matching metadata competes for the live-read budget. Prefer
        // full coverage before reading source; ties use stable identities.
        candidates.sort_by(|a, b| {
            b.coverage
                .cmp(&a.coverage)
                .then_with(|| reviewed_rank(&a.record).cmp(&reviewed_rank(&b.record)))
                .then_with(|| a.record.citation().cmp(&b.record.citation()))
        });
        let matched = candidates.len();
        let verify_cap = if self.bounded_lookup {
            purpose_verify_shortlist(limit)
        } else {
            VERIFY_LIMIT.max(limit)
        };
        candidates.truncate(verify_cap);
        let receipts = self.index_dir.as_ref().and_then(|dir| {
            match crate::indexing::freshness::FreshnessStore::open(dir, true) {
                crate::indexing::freshness::StoreState::Clean(store) => Some(store),
                crate::indexing::freshness::StoreState::Dirty(_) => None,
            }
        });
        for candidate in &mut candidates {
            candidate.freshness = candidate.record.freshness(
                self.live_hash(&candidate.record, receipts.as_ref())
                    .as_deref(),
            );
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
        Ok((candidates, matched))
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
        let mut docs = Vec::new();
        let mut gaps = Vec::new();
        let (candidates, matched) = match self.match_candidates(terms, limit) {
            Ok(result) => result,
            Err(error) => {
                return (
                    docs,
                    vec![crate::query::Gap {
                        kind: "purpose-unavailable".into(),
                        detail: format!("purpose metadata could not be read: {error}"),
                    }],
                );
            }
        };
        if matched > candidates.len() {
            gaps.push(crate::query::Gap {
                kind: "purpose-capped".into(),
                detail: format!("serving {} of {matched} matching purpose records; verification shortlist capped at {}", candidates.len(), if self.bounded_lookup { purpose_verify_shortlist(limit) } else { VERIFY_LIMIT.max(limit) }),
            });
        }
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
            doc.freshness =
                crate::explain::adapter::source::to_generic_freshness(candidate.freshness);
            // Direct-topic bar shared with indexed docs: a heading/label
            // hit, or full term coverage in the purpose text, counts as
            // the maximal-topic signal admission and arbitration read.
            let direct = candidate.heading_hit || candidate.coverage >= terms.len().max(1);
            doc.payload = CodannaPayloadCodec::encode_purpose(record, candidate.coverage, direct);
            gaps.extend(record.gaps_for_freshness(candidate.freshness));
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
    fn aggregate_purpose_is_unverified_after_member_edit() {
        let workspace = tempfile::tempdir().expect("workspace");
        let member = workspace.path().join("worker.rs");
        std::fs::write(&member, "pub fn initial() {}\n").unwrap();
        std::fs::write(workspace.path().join("Cargo.toml"), "[workspace]\n").unwrap();
        let make = |subject| {
            PurposeRecord::new(
                subject,
                "Depot roster",
                PurposeOrigin::ReviewAnnotated,
                PurposeReviewState::Reviewed,
                "original-tree-hash",
            )
        };
        let (_index_dir, index) = index_with(&[
            make(PurposeSubject::Directory(PathBuf::from("."))),
            make(PurposeSubject::Crate(PathBuf::from("Cargo.toml"))),
        ]);
        let source = PurposeMetadataSource::new(index, workspace.path().to_path_buf());
        std::fs::write(&member, "pub fn changed() {}\n").unwrap();
        let (docs, gaps) = source.collect(&["depot".into()], 5);
        assert_eq!(docs.len(), 2);
        for doc in docs {
            assert_eq!(
                doc.freshness,
                fluent_grounding::grounded::Freshness::Unverified,
                "{}",
                doc.citation.key
            );
        }
        assert_eq!(
            gaps.iter()
                .filter(|gap| gap.kind == "purpose-unverified")
                .count(),
            2
        );
    }

    #[test]
    fn purpose_lookup_reaches_matches_beyond_the_scan_prefix() {
        let workspace = tempfile::tempdir().unwrap();
        let records: Vec<_> = (0..65)
            .map(|n| {
                PurposeRecord::new(
                    PurposeSubject::File(PathBuf::from(format!("item{n:03}.rs"))),
                    format!("Depot roster item{n:03}"),
                    PurposeOrigin::ReviewAnnotated,
                    PurposeReviewState::Reviewed,
                    "fixture-hash",
                )
            })
            .collect();
        let (_index_dir, index) = index_with(&records);
        let source = PurposeMetadataSource::new(index, workspace.path().to_path_buf());
        for n in 0..65 {
            let term = format!("item{n:03}");
            assert_eq!(
                source.candidates(std::slice::from_ref(&term), 1).len(),
                1,
                "sole matching record {term} was cut before scoring"
            );
        }
    }

    #[test]
    fn sufficiency_gate_requires_empty_code_pool() {
        assert!(should_supplement(0, true));
        assert!(!should_supplement(1, true));
        assert!(!should_supplement(0, false));
        assert!(!should_supplement_with_policy(1, true, false));
        assert!(should_supplement_with_policy(1, true, true));
        assert!(should_supplement_with_policy(0, true, false));
        assert!(should_supplement_with_policy(0, true, true));
        assert!(!should_supplement_with_policy(0, false, true));
        assert!(!should_supplement_with_policy(2, false, true));
    }

    #[test]
    fn bounded_lookup_matches_scan_shortlist_and_gaps() {
        let workspace = tempfile::tempdir().expect("workspace");
        let fresh_body = "pub fn depot_worker() {}\n";
        std::fs::write(workspace.path().join("worker.rs"), fresh_body).expect("worker");
        std::fs::write(workspace.path().join("stale.rs"), "pub fn old() {}\n").expect("stale");
        let fresh = PurposeRecord::new(
            PurposeSubject::File(PathBuf::from("worker.rs")),
            "Runs one depot roster step",
            PurposeOrigin::CommentDerived,
            PurposeReviewState::Unreviewed,
            crate::purpose::source_hash_for_text(fresh_body),
        );
        let stale = PurposeRecord::new(
            PurposeSubject::File(PathBuf::from("stale.rs")),
            "Runs depot roster stale record",
            PurposeOrigin::ReviewAnnotated,
            PurposeReviewState::Reviewed,
            "old-hash",
        );
        let archived = PurposeRecord::new(
            PurposeSubject::File(PathBuf::from("gone.rs")),
            "Depot roster archive note",
            PurposeOrigin::Synthesized,
            PurposeReviewState::Unreviewed,
            "missing-hash",
        );
        let archived = PurposeRecord {
            archived: true,
            ..archived
        };
        let (index_dir, index) = index_with(&[fresh, stale, archived]);
        let terms = crate::explain::docs::required_terms("depot roster");
        let scan = PurposeMetadataSource::new(Arc::clone(&index), workspace.path().to_path_buf());
        let bounded = PurposeMetadataSource::new(index, workspace.path().to_path_buf())
            .with_bounded_lookup(true);
        let (scan_docs, scan_gaps) = scan.collect(&terms, 5);
        let (bounded_docs, bounded_gaps) = bounded.collect(&terms, 5);
        assert_eq!(scan_docs, bounded_docs, "bounded lookup matches scan docs");
        assert_eq!(scan_gaps, bounded_gaps, "bounded lookup preserves gaps");
        assert!(
            bounded_gaps
                .iter()
                .any(|gap| gap.kind == "archived-metadata")
        );
        assert!(bounded_gaps.iter().any(|gap| gap.kind == "stale-excerpt"));
        assert!(
            scan_docs
                .iter()
                .any(|doc| doc.freshness == fluent_grounding::grounded::Freshness::Stale)
        );
        let _ = index_dir;
    }

    #[test]
    fn bounded_lookup_shortlist_is_bounded_with_named_gap() {
        let workspace = tempfile::tempdir().expect("workspace");
        let records: Vec<_> = (0..65)
            .map(|n| {
                PurposeRecord::new(
                    PurposeSubject::File(PathBuf::from(format!("item{n:03}.rs"))),
                    format!("Depot roster item{n:03}"),
                    PurposeOrigin::ReviewAnnotated,
                    PurposeReviewState::Reviewed,
                    "fixture-hash",
                )
            })
            .collect();
        let (_index_dir, index) = index_with(&records);
        let source = PurposeMetadataSource::new(index, workspace.path().to_path_buf())
            .with_bounded_lookup(true);
        assert_eq!(purpose_verify_shortlist(5), 5 + PURPOSE_VERIFY_SLACK);
        assert_eq!(purpose_verify_shortlist(64), VERIFY_LIMIT);
        assert_eq!(purpose_verify_shortlist(100), 100);
        let terms = crate::explain::docs::required_terms("depot roster");
        let (docs, gaps) = source.collect(&terms, 5);
        assert_eq!(docs.len(), 5);
        assert!(
            gaps.iter().any(|gap| gap.kind == "purpose-capped"),
            "shortlist gap names the cap: {gaps:?}"
        );
    }

    #[test]
    fn receipt_reuse_is_read_only_and_never_writes_freshness() {
        use crate::indexing::freshness::{FreshnessStore, StoreState};
        let workspace = tempfile::tempdir().expect("workspace");
        let body = "pub fn depot_worker() {}\n";
        std::fs::write(workspace.path().join("worker.rs"), body).expect("worker");
        let record = PurposeRecord::new(
            PurposeSubject::File(PathBuf::from("worker.rs")),
            "Runs one depot roster step",
            PurposeOrigin::CommentDerived,
            PurposeReviewState::Unreviewed,
            crate::purpose::source_hash_for_text(body),
        );
        let (index_dir, index) = index_with(&[record]);
        let mut store = FreshnessStore::open_for_write(index_dir.path());
        store
            .record_file(workspace.path(), "worker.rs")
            .expect("record file");
        store.commit().expect("commit receipts");
        let before = std::fs::read(index_dir.path().join("freshness.json")).expect("read receipts");
        let source = PurposeMetadataSource::new(index, workspace.path().to_path_buf())
            .with_bounded_lookup(true)
            .with_receipts(index_dir.path().to_path_buf());
        let terms = crate::explain::docs::required_terms("depot roster");
        let (docs, _gaps) = source.collect(&terms, 5);
        assert_eq!(docs.len(), 1);
        assert_eq!(
            docs[0].freshness,
            fluent_grounding::grounded::Freshness::Fresh
        );
        let after = std::fs::read(index_dir.path().join("freshness.json")).expect("read receipts");
        assert_eq!(before, after, "serving never mutates receipts");
        let clean = FreshnessStore::open(index_dir.path(), true);
        assert!(matches!(clean, StoreState::Clean(_)));
        assert_eq!(
            std::fs::read(index_dir.path().join("freshness.json")).expect("read receipts"),
            before
        );
    }
}
