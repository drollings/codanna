//! Purpose metadata: one typed owner for file, directory, and crate
//! purpose records synthesised from comments or supplied by review.
//!
//! Purpose text is metadata about a subject, never source text: it is
//! kept apart from `Symbol.doc_comment` so code authority, ranking, and
//! goldens are untouched. Provenance (`origin`, `review_state`,
//! `source_hash`) is verification truth; producer confidence never
//! upgrades it. No model calls and no writes happen here: records are
//! values; persistence lives with the sidecar owner.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// Purpose record schema version carried in every record.
pub const PURPOSE_SCHEMA_VERSION: u32 = 1;
/// Maximum served purpose characters; longer text truncates labelled.
pub const PURPOSE_TEXT_MAX_CHARS: usize = 280;

/// What a purpose record describes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "path", rename_all = "lowercase")]
pub enum PurposeSubject {
    /// One source file (workspace-relative path).
    File(PathBuf),
    /// One directory (workspace-relative path).
    Directory(PathBuf),
    /// One crate root directory (workspace-relative path).
    Crate(PathBuf),
}

impl PurposeSubject {
    /// Stable dedupe/index key: `kind:path` with portable separators.
    #[must_use]
    pub fn key(&self) -> String {
        let (kind, path) = match self {
            Self::File(path) => ("file", path),
            Self::Directory(path) => ("directory", path),
            Self::Crate(path) => ("crate", path),
        };
        format!("{kind}:{}", path.to_string_lossy().replace('\\', "/"))
    }

    /// Workspace-relative label shown in citations.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::File(path) | Self::Directory(path) => path.to_string_lossy().replace('\\', "/"),
            Self::Crate(path) => {
                let root = path.to_string_lossy().replace('\\', "/");
                if root.ends_with("Cargo.toml") {
                    root
                } else if root.is_empty() || root == "." {
                    "Cargo.toml".to_string()
                } else {
                    format!("{}/Cargo.toml", root.trim_end_matches('/'))
                }
            }
        }
    }

    /// Heading identity for the docs lane: `file purpose` and kin.
    #[must_use]
    pub const fn heading(&self) -> &'static str {
        match self {
            Self::File(_) => "file purpose",
            Self::Directory(_) => "directory purpose",
            Self::Crate(_) => "crate purpose",
        }
    }

    /// True only for file subjects (the only sidecar-backed kind).
    #[must_use]
    pub const fn is_file(&self) -> bool {
        matches!(self, Self::File(_))
    }
}

/// Where a purpose record came from (provenance, never confidence).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PurposeOrigin {
    /// Deterministic extraction from source comments.
    CommentDerived,
    /// Explicit review annotation (sidecar or review input).
    ReviewAnnotated,
    /// External synthesis supplied as input provenance only.
    Synthesized,
}

impl PurposeOrigin {
    /// Lowercase kebab spelling for JSON and prose.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CommentDerived => "comment-derived",
            Self::ReviewAnnotated => "review-annotated",
            Self::Synthesized => "synthesized",
        }
    }

    /// Merge strength: reviewed annotations outrank synthesis, which
    /// outranks comment derivation. Provenance only; never confidence.
    #[must_use]
    pub const fn strength(self) -> u8 {
        match self {
            Self::CommentDerived => 0,
            Self::Synthesized => 1,
            Self::ReviewAnnotated => 2,
        }
    }
}

/// Whether a human/review step accepted the record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PurposeReviewState {
    /// Not yet reviewed; never presented as fresh verified source.
    Unreviewed,
    /// Reviewed and accepted.
    Reviewed,
}

impl PurposeReviewState {
    /// Lowercase spelling for JSON and prose.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unreviewed => "unreviewed",
            Self::Reviewed => "reviewed",
        }
    }
}

/// One versioned purpose record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PurposeRecord {
    /// Schema version (`PURPOSE_SCHEMA_VERSION`).
    pub version: u32,
    /// Subject the purpose describes.
    pub subject: PurposeSubject,
    /// Concise purpose text (first statement, capped).
    pub purpose: String,
    /// Provenance origin.
    pub origin: PurposeOrigin,
    /// Review state.
    pub review_state: PurposeReviewState,
    /// Hash of the source bytes the record was derived from.
    pub source_hash: String,
    /// Optional review reference or producer audit identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_ref: Option<String>,
    /// True when the source file is gone; the record is archived.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub archived: bool,
}

impl PurposeRecord {
    /// Build a record at the current schema version.
    #[must_use]
    pub fn new(
        subject: PurposeSubject,
        purpose: impl Into<String>,
        origin: PurposeOrigin,
        review_state: PurposeReviewState,
        source_hash: impl Into<String>,
    ) -> Self {
        Self {
            version: PURPOSE_SCHEMA_VERSION,
            subject,
            purpose: purpose.into(),
            origin,
            review_state,
            source_hash: source_hash.into(),
            review_ref: None,
            archived: false,
        }
    }

    /// Citation identity: `path :: file purpose` and kin.
    #[must_use]
    pub fn citation(&self) -> String {
        crate::query::citation_label(&self.subject.label(), self.subject.heading())
    }

    /// Freshness against live source bytes: matching hash is fresh,
    /// changed bytes are stale, missing bytes stay unverified. Archived
    /// records never read fresh.
    #[must_use]
    pub fn freshness(&self, live_source_hash: Option<&str>) -> crate::query::Freshness {
        if self.archived {
            return crate::query::Freshness::Unverified;
        }
        match live_source_hash {
            Some(hash) if hash == self.source_hash => crate::query::Freshness::Fresh,
            Some(_) => crate::query::Freshness::Stale,
            None => crate::query::Freshness::Unverified,
        }
    }

    /// Named gaps for this record against live bytes: stale source and
    /// archived/missing source stay labelled, never silent.
    #[must_use]
    pub fn gaps(&self, live_source_hash: Option<&str>) -> Vec<crate::query::Gap> {
        self.gaps_for_freshness(self.freshness(live_source_hash))
    }

    pub(crate) fn gaps_for_freshness(
        &self,
        freshness: crate::query::Freshness,
    ) -> Vec<crate::query::Gap> {
        let mut gaps = Vec::new();
        match freshness {
            crate::query::Freshness::Stale => gaps.push(crate::query::Gap {
                kind: crate::query::GAP_STALE_EXCERPT.to_string(),
                detail: format!(
                    "purpose metadata for {} predates the current source bytes",
                    self.citation()
                ),
            }),
            crate::query::Freshness::Unverified if !self.archived && !self.subject.is_file() => {
                gaps.push(crate::query::Gap {
                    kind: "purpose-unverified".to_string(),
                    detail: format!(
                        "purpose metadata for {} has no verified aggregate source hash",
                        self.citation()
                    ),
                })
            }
            crate::query::Freshness::Unverified => gaps.push(crate::query::Gap {
                kind: "archived-metadata".to_string(),
                detail: format!(
                    "purpose metadata for {} has no live source; served as archived metadata",
                    self.citation()
                ),
            }),
            crate::query::Freshness::Fresh => {}
        }
        gaps
    }

    /// Provenance label for rendering: origin plus review state, so
    /// unreviewed synthesis never masquerades as verified source.
    #[must_use]
    pub fn provenance_label(&self) -> String {
        format!("{} / {}", self.origin.as_str(), self.review_state.as_str())
    }
}

/// Source hash for exact-byte comparison (shared hash owner).
#[must_use]
pub fn source_hash_for_text(text: &str) -> String {
    crate::indexing::calculate_hash(text)
}

/// First-statement purpose text: first non-empty comment line, capped.
#[must_use]
pub fn purpose_text(doc_comment: &str) -> Option<String> {
    let line = doc_comment
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    let first = line
        .split_once(". ")
        .map_or(line, |(head, _)| head)
        .trim_end_matches('.')
        .trim();
    if first.is_empty() {
        return None;
    }
    let capped: String = first.chars().take(PURPOSE_TEXT_MAX_CHARS).collect();
    Some(capped)
}

/// Deterministic file purpose from extracted symbols.
///
/// Prefers module/global/package-scoped documented symbols (earliest
/// declaration wins), then any documented symbol in the same file.
/// Symbols from other files never contribute. No model calls.
#[must_use]
pub fn extract_comment_purpose(
    symbols: &[crate::Symbol],
    source_hash: &str,
) -> Option<PurposeRecord> {
    let mut scoped: Vec<&crate::Symbol> = Vec::new();
    let mut fallback: Vec<&crate::Symbol> = Vec::new();
    for symbol in symbols {
        let Some(doc) = symbol.doc_comment.as_deref() else {
            continue;
        };
        if purpose_text(doc).is_none() {
            continue;
        }
        let module_scoped = matches!(
            symbol.scope_context,
            Some(
                crate::ScopeContext::Module
                    | crate::ScopeContext::Global
                    | crate::ScopeContext::Package
            )
        ) || symbol.scope_context.is_none();
        (if module_scoped {
            &mut scoped
        } else {
            &mut fallback
        })
        .push(symbol);
    }
    fn pick<'a>(pool: &[&'a crate::Symbol]) -> Option<&'a crate::Symbol> {
        pool.iter()
            .min_by_key(|symbol| (symbol.range.start_line, symbol.range.start_column))
            .copied()
    }
    let symbol = pick(&scoped).or_else(|| pick(&fallback))?;
    let doc = symbol.doc_comment.as_deref()?;
    let text = purpose_text(doc)?;
    Some(PurposeRecord::new(
        PurposeSubject::File(PathBuf::from(symbol.file_path.as_ref())),
        text,
        PurposeOrigin::CommentDerived,
        PurposeReviewState::Unreviewed,
        source_hash.to_string(),
    ))
}

/// Merge records by subject: reviewed beats unreviewed, then origin
/// strength, then earliest purpose text. Output sorted by subject key
/// so indexing order is deterministic.
#[must_use]
pub fn merge_by_subject(records: Vec<PurposeRecord>) -> Vec<PurposeRecord> {
    fn rank(record: &PurposeRecord) -> (u8, u8) {
        (
            match record.review_state {
                PurposeReviewState::Reviewed => 1,
                PurposeReviewState::Unreviewed => 0,
            },
            record.origin.strength(),
        )
    }
    let mut by_subject: std::collections::HashMap<String, PurposeRecord> = HashMap::new();
    for record in records {
        let key = record.subject.key();
        match by_subject.get(&key) {
            Some(existing) if rank(existing) >= rank(&record) => {}
            _ => {
                by_subject.insert(key, record);
            }
        }
    }
    let mut out: Vec<PurposeRecord> = by_subject.into_values().collect();
    out.sort_by_key(|record| record.subject.key());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FileId, Range, Symbol, SymbolId, SymbolKind};

    fn symbol(
        name: &str,
        doc: Option<&str>,
        line: u32,
        scope: Option<crate::ScopeContext>,
    ) -> Symbol {
        let mut s = Symbol::new(
            SymbolId::new(1).unwrap(),
            name,
            SymbolKind::Function,
            FileId::new(1).unwrap(),
            Range::new(line, 0, line, 10),
        );
        s.file_path = "src/worker.rs".into();
        s.doc_comment = doc.map(Into::into);
        s.scope_context = scope;
        s
    }

    #[test]
    fn record_round_trips_through_json() {
        let record = PurposeRecord::new(
            PurposeSubject::File(PathBuf::from("src/worker.rs")),
            "Runs one bounded step per request",
            PurposeOrigin::CommentDerived,
            PurposeReviewState::Unreviewed,
            "abc123",
        );
        let encoded = serde_json::to_string(&record).expect("encode");
        let decoded: PurposeRecord = serde_json::from_str(&encoded).expect("decode");
        assert_eq!(decoded, record);
        assert_eq!(decoded.version, PURPOSE_SCHEMA_VERSION);
        assert_eq!(decoded.citation(), "src/worker.rs :: file purpose");
    }

    #[test]
    fn extraction_prefers_module_doc_and_handles_missing() {
        let symbols = vec![
            symbol(
                "helper",
                Some("Inner helper does things"),
                9,
                Some(crate::ScopeContext::Local {
                    hoisted: false,
                    parent_name: None,
                    parent_kind: None,
                }),
            ),
            symbol(
                "worker",
                Some("Runs one bounded step. Extra detail here."),
                3,
                Some(crate::ScopeContext::Module),
            ),
        ];
        let record = extract_comment_purpose(&symbols, "hash1").expect("extracts");
        assert_eq!(record.purpose, "Runs one bounded step");
        assert_eq!(record.origin, PurposeOrigin::CommentDerived);
        assert_eq!(
            record.subject,
            PurposeSubject::File(PathBuf::from("src/worker.rs"))
        );

        let undocumented = vec![symbol("bare", None, 1, None)];
        assert!(extract_comment_purpose(&undocumented, "hash1").is_none());
    }

    #[test]
    fn extraction_keeps_unicode_comment_text() {
        let symbols = vec![symbol("worker", Some("调度单个有界步骤"), 1, None)];
        let record = extract_comment_purpose(&symbols, "h").expect("extracts");
        assert_eq!(record.purpose, "调度单个有界步骤");
    }

    #[test]
    fn freshness_and_gaps_follow_live_hash() {
        let mut record = PurposeRecord::new(
            PurposeSubject::Directory(PathBuf::from("src")),
            "Scheduling workers",
            PurposeOrigin::ReviewAnnotated,
            PurposeReviewState::Reviewed,
            "hash-a",
        );
        assert_eq!(
            record.freshness(Some("hash-a")),
            crate::query::Freshness::Fresh
        );
        assert!(record.gaps(Some("hash-a")).is_empty());
        assert_eq!(
            record.freshness(Some("hash-b")),
            crate::query::Freshness::Stale
        );
        assert_eq!(
            record.gaps(Some("hash-b"))[0].kind,
            crate::query::GAP_STALE_EXCERPT
        );
        assert_eq!(record.freshness(None), crate::query::Freshness::Unverified);
        assert_eq!(record.gaps(None)[0].kind, "purpose-unverified");

        record.archived = true;
        assert_eq!(
            record.freshness(Some("hash-a")),
            crate::query::Freshness::Unverified
        );
        assert_eq!(record.gaps(Some("hash-a"))[0].kind, "archived-metadata");
    }

    #[test]
    fn crate_citation_uses_manifest_label() {
        let record = PurposeRecord::new(
            PurposeSubject::Crate(PathBuf::from("crates/engine")),
            "Engine crate",
            PurposeOrigin::Synthesized,
            PurposeReviewState::Unreviewed,
            "h",
        );
        assert_eq!(
            record.citation(),
            "crates/engine/Cargo.toml :: crate purpose"
        );
        assert_eq!(record.provenance_label(), "synthesized / unreviewed");
    }

    #[test]
    fn merge_prefers_reviewed_records() {
        let derived = PurposeRecord::new(
            PurposeSubject::File(PathBuf::from("src/a.rs")),
            "derived",
            PurposeOrigin::CommentDerived,
            PurposeReviewState::Unreviewed,
            "h",
        );
        let reviewed = PurposeRecord::new(
            PurposeSubject::File(PathBuf::from("src/a.rs")),
            "reviewed",
            PurposeOrigin::ReviewAnnotated,
            PurposeReviewState::Reviewed,
            "h",
        );
        let merged = merge_by_subject(vec![derived, reviewed]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].purpose, "reviewed");
    }
}
